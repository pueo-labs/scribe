package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.design/x/hotkey"
)

type testKey struct {
	fail   bool
	active bool
	down   chan hotkey.Event
}

func (k *testKey) Register() error {
	if k.fail {
		return errors.New("busy")
	}
	k.active = true
	return nil
}
func (k *testKey) Unregister() error            { k.active = false; close(k.down); return nil }
func (k *testKey) Keydown() <-chan hotkey.Event { return k.down }

func fakeDesktop(t *testing.T) (*testKey, *testKey) {
	t.Helper()
	previous := ui
	a, b := &testKey{down: make(chan hotkey.Event)}, &testKey{down: make(chan hotkey.Event)}
	dictateCode, readCode = hotkey.KeyF9, hotkey.KeyF8
	ui = desktop{
		key: func(k hotkey.Key) shortcut {
			if k == hotkey.KeyF9 {
				return a
			}
			return b
		},
		tooltip: func(string) {}, quit: func() {},
		menu: func() (<-chan struct{}, <-chan struct{}) { return nil, nil },
	}
	t.Cleanup(func() {
		ui = previous
		conn = nil
		registered = nil
		runtimeErr = nil
		quitting.Store(false)
	})
	return a, b
}

func TestStartupInput(t *testing.T) {
	for _, tc := range []struct{ args, capability, want string }{
		{"-port 65536", "token", "valid -port"},
		{"-port 1", "", "missing"},
		{"-port 1 -dictate Q", "token", "dictate hotkey"},
		{"-port 1 -read Q", "token", "read hotkey"},
		{"-port 1", "token", "-icon"},
		{"-port 1 -icon missing.ico", "token", "read tray icon"},
	} {
		err := run(strings.Fields(tc.args), strings.NewReader(tc.capability))
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: %v", tc.args, err)
		}
	}
	for _, bad := range []string{"\n", "bad\rvalue\n"} {
		if _, err := readCapability(strings.NewReader(bad)); err == nil {
			t.Error("accepted invalid line")
		}
	}
}

func TestStartupHandshake(t *testing.T) {
	fakeDesktop(t)
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	icon := filepath.Join(t.TempDir(), "test.ico")
	if err := os.WriteFile(icon, []byte("synthetic"), 0600); err != nil {
		t.Fatal(err)
	}
	result := make(chan error, 1)
	go func() {
		peer, err := listener.Accept()
		if err != nil {
			result <- err
			return
		}
		defer peer.Close()
		peer.SetDeadline(time.Now().Add(5 * time.Second))
		line, err := bufio.NewReader(peer).ReadString('\n')
		if err != nil || line != "AUTH sample\n" {
			result <- fmt.Errorf("unexpected handshake %v", err)
			return
		}
		_, err = io.WriteString(peer, "AUTH OK\r\nSTATE:idle\n")
		result <- err
	}()
	started := false
	ui.run = func(ready, exit func()) {
		started = true
		line, err := serviceReader.ReadString('\n')
		if err != nil || line != "STATE:idle\n" {
			t.Errorf("lost first buffered state: %v", err)
		}
	}
	args := []string{"-port", fmt.Sprint(listener.Addr().(*net.TCPAddr).Port), "-icon", icon}
	if err := run(args, strings.NewReader("sample\n")); err != nil {
		t.Fatal(err)
	}
	if err := <-result; err != nil || !started {
		t.Fatalf("startup: %v", err)
	}
}

func TestReplyMustFitInOneBoundedLine(t *testing.T) {
	client, peer := net.Pipe()
	defer client.Close()
	defer peer.Close()
	go func() {
		bufio.NewReader(peer).ReadString('\n')
		io.WriteString(peer, strings.Repeat("x", 512))
	}()
	if _, err := authenticate(client, "sample"); !errors.Is(err, bufio.ErrBufferFull) {
		t.Fatalf("oversized reply: %v", err)
	}
	if _, err := authenticate(client, "bad\nline"); err == nil {
		t.Error("accepted newline")
	}
}

func TestReadyRollsBackAndReportsFailure(t *testing.T) {
	for _, which := range []string{"dictate", "read", "readiness"} {
		t.Run(which, func(t *testing.T) {
			a, b := fakeDesktop(t)
			a.fail, b.fail = which == "dictate", which == "read"
			onReady()
			if err := getRuntimeError(); err == nil || !strings.Contains(err.Error(), which) {
				t.Fatalf("wrong failure: %v", err)
			}
			if which == "read" && a.active {
				t.Fatal("first registration leaked")
			}
			onExit()
			if a.active || b.active || len(registered) != 0 {
				t.Fatal("shortcut left active")
			}
		})
	}
}

func TestStateUpdatesAndDisconnect(t *testing.T) {
	fakeDesktop(t)
	var got []string
	ui.tooltip = func(s string) { got = append(got, s) }
	monitorService(bufio.NewReader(strings.NewReader("ignored\nSTATE:idle\nSTATE:recording\nSTATE:transcribing\nSTATE:speaking\nSTATE:error\nSTATE:stopped\nSTATE:unknown\n")))
	want := "Scribe - Ready,Scribe - Recording,Scribe - Transcribing,Scribe - Reading Aloud,Scribe - Error,Scribe - Stopped"
	if strings.Join(got, ",") != want {
		t.Fatalf("unexpected tooltips %v", got)
	}
	if err := getRuntimeError(); err == nil || !strings.Contains(err.Error(), "closed unexpectedly") {
		t.Fatal(err)
	}
}

func TestMenuAndShortcutCommands(t *testing.T) {
	a, b := fakeDesktop(t)
	if err := setupHotkeys(); err != nil {
		t.Fatal(err)
	}
	client, peer := net.Pipe()
	conn = client
	defer client.Close()
	defer peer.Close()
	peer.SetReadDeadline(time.Now().Add(5 * time.Second))
	menu, quit := make(chan struct{}, 1), make(chan struct{}, 1)
	done := make(chan struct{})
	go func() { defer close(done); listen(menu, quit, a.Keydown(), b.Keydown()) }()
	reader := bufio.NewReader(peer)
	check := func(want string) {
		t.Helper()
		line, err := reader.ReadString('\n')
		if err != nil || line != want+"\n" {
			t.Fatalf("expected %s, got %q: %v", want, line, err)
		}
	}
	menu <- struct{}{}
	check("DICTATE")
	a.down <- hotkey.Event{}
	check("DICTATE")
	b.down <- hotkey.Event{}
	check("READ")
	quit <- struct{}{}
	check("QUIT")
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("listener did not quit")
	}
	onExit()
	if !quitting.Load() || a.active || b.active || getRuntimeError() != nil {
		t.Fatal("unclean shutdown")
	}
}

func TestServiceReadFailureAndExpectedEOF(t *testing.T) {
	fakeDesktop(t)
	monitorService(bufio.NewReader(strings.NewReader(strings.Repeat("x", bufio.MaxScanTokenSize+1))))
	if err := getRuntimeError(); err == nil || !strings.Contains(err.Error(), "connection failed") {
		t.Fatal(err)
	}
	beginShutdown()
	runtimeErr = nil
	monitorService(bufio.NewReader(strings.NewReader("")))
	if getRuntimeError() != nil {
		t.Fatal("late EOF after quit was reported")
	}
	if err := setupHotkeys(); err == nil {
		t.Fatal("registered after shutdown")
	}
}

func TestClosedMenuAndHotkeyChannels(t *testing.T) {
	fakeDesktop(t)
	closed := make(chan struct{})
	close(closed)
	key := make(chan hotkey.Event)
	close(key)
	listen(closed, nil, nil, nil)
	listen(nil, closed, nil, nil)
	listen(nil, nil, key, nil)
	listen(nil, nil, nil, key)
	if getRuntimeError() != nil || quitting.Load() {
		t.Fatal("closed channel triggered a command")
	}
}

func TestCommandFailureStopsListener(t *testing.T) {
	fakeDesktop(t)
	client, peer := net.Pipe()
	defer client.Close()
	peer.Close()
	conn = client
	menu := make(chan struct{}, 1)
	menu <- struct{}{}
	listen(menu, nil, nil, nil)
	if err := getRuntimeError(); err == nil || !errors.Is(err, io.ErrClosedPipe) {
		t.Fatalf("missing disconnect: %v", err)
	}
}

func TestIncompleteAuthentication(t *testing.T) {
	client, peer := net.Pipe()
	defer client.Close()
	go func() {
		defer peer.Close()
		bufio.NewReader(peer).ReadString('\n')
		io.WriteString(peer, "AUTH OK")
	}()
	if _, err := authenticate(client, "sample"); !errors.Is(err, io.EOF) {
		t.Fatalf("unterminated reply: %v", err)
	}
}

type commandProbe struct {
	net.Conn
	deadlines []time.Time
}

func (c *commandProbe) SetWriteDeadline(deadline time.Time) error {
	c.deadlines = append(c.deadlines, deadline)
	return nil
}

func (c *commandProbe) Write(_ []byte) (int, error) { return 0, os.ErrDeadlineExceeded }

func TestWriteFailureClearsDeadlineAndRejectsLateCommands(t *testing.T) {
	fakeDesktop(t)
	probe := &commandProbe{}
	conn = probe
	before := time.Now()
	if err := sendCommand("READ"); !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatal(err)
	}
	if len(probe.deadlines) != 2 || probe.deadlines[0].Before(before.Add(5*time.Second)) || probe.deadlines[0].After(time.Now().Add(5*time.Second)) || !probe.deadlines[1].IsZero() {
		t.Fatalf("deadlines: %v", probe.deadlines)
	}
	beginShutdown()
	if err := sendCommand("DICTATE"); err == nil || len(probe.deadlines) != 2 {
		t.Fatal("command reached connection after shutdown")
	}
}
