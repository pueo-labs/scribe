package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"fyne.io/systray"
	"golang.design/x/hotkey"
)

var (
	port          int
	dictateKey    string
	readKey       string
	iconPath      string
	dictateCode   hotkey.Key
	readCode      hotkey.Key
	iconData      []byte
	conn          net.Conn
	serviceReader *bufio.Reader
	writeMu       sync.Mutex
	runtimeErrMu  sync.Mutex
	runtimeErr    error
	registeredMu  sync.Mutex
	registered    []shortcut
	quitting      atomic.Bool
)

// Only the desktop adapter may register global keys or change the system tray.
type shortcut interface {
	Register() error
	Unregister() error
	Keydown() <-chan hotkey.Event
}

type desktop struct {
	run     func(func(), func())
	quit    func()
	tooltip func(string)
	menu    func() (<-chan struct{}, <-chan struct{})
	key     func(hotkey.Key) shortcut
}

var ui = desktop{
	run:     systray.Run,
	quit:    systray.Quit,
	tooltip: systray.SetTooltip,
	key:     func(code hotkey.Key) shortcut { return hotkey.New([]hotkey.Modifier{}, code) },
	menu: func() (<-chan struct{}, <-chan struct{}) {
		systray.SetTitle("Scribe")
		systray.SetIcon(iconData)
		dictate := systray.AddMenuItem("Start/Stop Dictation ("+dictateKey+")", "Toggle dictation")
		systray.AddSeparator()
		quit := systray.AddMenuItem("Quit", "Quit Scribe")
		return dictate.ClickedCh, quit.ClickedCh
	},
}

func main() {
	if err := run(os.Args[1:], os.Stdin); err != nil && err != flag.ErrHelp {
		log.Printf("Scribe native tray stopped: %v", err)
		os.Exit(1)
	}
}

func run(args []string, input io.Reader) error {
	flags := flag.NewFlagSet("scribe-tray", flag.ContinueOnError)
	flags.IntVar(&port, "port", 0, "Port for Python IPC server")
	flags.StringVar(&dictateKey, "dictate", "F9", "Hotkey for dictation")
	flags.StringVar(&readKey, "read", "F8", "Hotkey for read aloud")
	flags.StringVar(&iconPath, "icon", "", "Path to the canonical Scribe tray icon")
	if err := flags.Parse(args); err != nil {
		return err
	}

	if port <= 0 || port > 65535 {
		return fmt.Errorf("must provide a valid -port")
	}
	token, err := readCapability(input)
	if err != nil {
		return err
	}

	dictateCode, readCode, err = validateHotkeys(dictateKey, readKey)
	if err != nil {
		return err
	}
	if iconPath == "" {
		return fmt.Errorf("must provide the canonical -icon path")
	}
	iconData, err = os.ReadFile(iconPath)
	if err != nil {
		return fmt.Errorf("read tray icon: %w", err)
	}

	conn, err = net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", port), 5*time.Second)
	if err != nil {
		return fmt.Errorf("connect to Python service: %w", err)
	}
	defer conn.Close()

	serviceReader, err = authenticate(conn, token)
	token = ""
	if err != nil {
		return err
	}

	ui.run(onReady, onExit)
	return getRuntimeError()
}

func readCapability(reader io.Reader) (string, error) {
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 64), 512)
	if !scanner.Scan() {
		if err := scanner.Err(); err != nil {
			return "", fmt.Errorf("read native tray IPC capability: %w", err)
		}
		return "", fmt.Errorf("missing native tray IPC capability")
	}
	token := scanner.Text()
	if token == "" || strings.ContainsAny(token, "\r\n") {
		return "", fmt.Errorf("missing or invalid native tray IPC capability")
	}
	return token, nil
}

func authenticate(connection net.Conn, token string) (*bufio.Reader, error) {
	if token == "" || strings.ContainsAny(token, "\r\n") {
		return nil, fmt.Errorf("invalid native tray IPC capability")
	}
	if err := connection.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return nil, fmt.Errorf("set authentication deadline: %w", err)
	}
	defer func() {
		_ = connection.SetDeadline(time.Time{})
	}()
	if _, err := fmt.Fprintf(connection, "AUTH %s\n", token); err != nil {
		return nil, fmt.Errorf("send native tray authentication: %w", err)
	}
	reader := bufio.NewReaderSize(connection, 512)
	response, err := reader.ReadSlice('\n')
	if err != nil {
		return nil, fmt.Errorf("read native tray authentication: %w", err)
	}
	if string(response) != "AUTH OK\n" && string(response) != "AUTH OK\r\n" {
		return nil, fmt.Errorf("native tray IPC authentication rejected")
	}
	return reader, nil
}

func monitorService(reader *bufio.Reader) {
	scanner := bufio.NewScanner(reader)
	for scanner.Scan() {
		message := scanner.Text()
		if strings.HasPrefix(message, "STATE:") {
			updateTrayState(strings.TrimPrefix(message, "STATE:"))
		}
	}
	if quitting.Load() {
		return
	}
	if err := scanner.Err(); err != nil {
		failTray(fmt.Errorf("Python service connection failed: %w", err))
		return
	}
	failTray(fmt.Errorf("Python service connection closed unexpectedly"))
}

func updateTrayState(state string) {
	switch state {
	case "idle":
		ui.tooltip("Scribe - Ready")
	case "recording":
		ui.tooltip("Scribe - Recording")
	case "transcribing":
		ui.tooltip("Scribe - Transcribing")
	case "speaking":
		ui.tooltip("Scribe - Reading Aloud")
	case "error":
		ui.tooltip("Scribe - Error")
	case "stopped":
		ui.tooltip("Scribe - Stopped")
	}
}

func onReady() {
	ui.tooltip("Scribe - Starting")
	if err := setupHotkeys(); err != nil {
		failTray(err)
		return
	}
	dictate, quit := ui.menu()
	if err := sendCommand("READY"); err != nil {
		failTray(fmt.Errorf("confirm native tray readiness: %w", err))
		return
	}
	registeredMu.Lock()
	if len(registered) != 2 {
		registeredMu.Unlock()
		failTray(fmt.Errorf("hotkeys unavailable"))
		return
	}
	dictateKeyDown, readKeyDown := registered[0].Keydown(), registered[1].Keydown()
	registeredMu.Unlock()
	go monitorService(serviceReader)
	go listen(dictate, quit, dictateKeyDown, readKeyDown)
}

func listen(dictate, quit <-chan struct{}, dictateKeyDown, readKeyDown <-chan hotkey.Event) {
	for {
		command := "DICTATE"
		select {
		case _, ok := <-dictate:
			if !ok {
				return
			}
		case _, ok := <-dictateKeyDown:
			if !ok {
				return
			}
		case _, ok := <-readKeyDown:
			if !ok {
				return
			}
			command = "READ"
		case _, ok := <-quit:
			if !ok || beginShutdown() {
				return
			}
			if err := sendCommand("QUIT"); err != nil {
				log.Printf("Could not notify Python service during quit: %v", err)
			}
			ui.quit()
			return
		}
		if quitting.Load() {
			return
		}
		if err := sendCommand(command); err != nil {
			failTray(err)
			return
		}
	}
}

func sendCommand(command string) error {
	writeMu.Lock()
	defer writeMu.Unlock()
	// Check under the write lock so a queued command cannot follow QUIT.
	if quitting.Load() && command != "QUIT" {
		return fmt.Errorf("native tray is shutting down")
	}
	if conn == nil {
		return fmt.Errorf("native tray IPC connection is unavailable")
	}
	if err := conn.SetWriteDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return fmt.Errorf("set command deadline: %w", err)
	}
	defer func() { _ = conn.SetWriteDeadline(time.Time{}) }()
	if _, err := fmt.Fprintf(conn, "%s\n", command); err != nil {
		return fmt.Errorf("send %s command: %w", strings.ToLower(command), err)
	}
	return nil
}

func functionKey(value string) (hotkey.Key, error) {
	keys := map[string]hotkey.Key{
		"F6":  hotkey.KeyF6,
		"F7":  hotkey.KeyF7,
		"F8":  hotkey.KeyF8,
		"F9":  hotkey.KeyF9,
		"F10": hotkey.KeyF10,
		"F11": hotkey.KeyF11,
		"F12": hotkey.KeyF12,
	}
	canonical := strings.ToUpper(strings.TrimSpace(value))
	key, ok := keys[canonical]
	if !ok {
		return 0, fmt.Errorf("native tray hotkey %q is unsupported; use F6 through F12", value)
	}
	return key, nil
}

func validateHotkeys(dictate string, read string) (hotkey.Key, hotkey.Key, error) {
	dictateResolved, err := functionKey(dictate)
	if err != nil {
		return 0, 0, fmt.Errorf("dictate hotkey: %w", err)
	}
	readResolved, err := functionKey(read)
	if err != nil {
		return 0, 0, fmt.Errorf("read hotkey: %w", err)
	}
	if dictateResolved == readResolved {
		return 0, 0, fmt.Errorf("dictate and read hotkeys must be different")
	}
	return dictateResolved, readResolved, nil
}

func setupHotkeys() error {
	registeredMu.Lock()
	defer registeredMu.Unlock()
	if quitting.Load() {
		return fmt.Errorf("tray is shutting down")
	}
	dictateHotkey := ui.key(dictateCode)
	if err := dictateHotkey.Register(); err != nil {
		return fmt.Errorf("register dictate hotkey %s: %w", dictateKey, err)
	}
	readHotkey := ui.key(readCode)
	if err := readHotkey.Register(); err != nil {
		_ = dictateHotkey.Unregister()
		return fmt.Errorf("register read hotkey %s: %w", readKey, err)
	}
	registered = []shortcut{dictateHotkey, readHotkey}
	return nil
}

func failTray(err error) {
	runtimeErrMu.Lock()
	if quitting.Load() {
		runtimeErrMu.Unlock()
		return
	}
	if runtimeErr == nil {
		runtimeErr = err
	}
	runtimeErrMu.Unlock()
	ui.quit()
}

func beginShutdown() bool {
	runtimeErrMu.Lock()
	alreadyQuitting := quitting.Swap(true)
	runtimeErrMu.Unlock()
	return alreadyQuitting
}

func getRuntimeError() error {
	runtimeErrMu.Lock()
	defer runtimeErrMu.Unlock()
	return runtimeErr
}

func onExit() {
	alreadyQuitting := beginShutdown()
	if !alreadyQuitting {
		if err := sendCommand("QUIT"); err != nil && getRuntimeError() == nil {
			log.Printf("Could not notify Python service during shutdown: %v", err)
		}
	}
	registeredMu.Lock()
	keys := registered
	registered = nil
	registeredMu.Unlock()
	for _, key := range keys {
		if err := key.Unregister(); err != nil {
			log.Printf("Could not unregister native hotkey: %v", err)
		}
	}
}
