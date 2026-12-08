use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::fs::File;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

struct DbfsAccumulator {
    sum_sq: f64,
    count: u64,
}

impl DbfsAccumulator {
    fn new() -> Self {
        Self {
            sum_sq: 0.0,
            count: 0,
        }
    }

    #[inline]
    fn push_sample(&mut self, sample: f64) {
        self.sum_sq += sample * sample;
        self.count += 1;
    }

    fn finalize(&self) -> f32 {
        if self.count == 0 {
            return f32::NEG_INFINITY;
        }
        let rms = (self.sum_sq / self.count as f64).sqrt();
        if rms == 0.0 {
            return f32::NEG_INFINITY;
        }
        (20.0 * rms.log10()) as f32
    }
}

const MAX_SAMPLE_RATE_HZ: usize = 768_000;
const MAX_CHUNKS: u32 = 1_000_000;

fn validate_sample_rate(sample_rate: usize) -> Result<usize, &'static str> {
    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE_HZ {
        return Err("sample_rate must be between 1 and 768000 Hz");
    }
    Ok(sample_rate)
}

fn bounded_chunk_endpoints(
    candidate_points_ms: &[u32],
    duration_ms: u32,
    cap_ms: u32,
) -> Result<Vec<u32>, &'static str> {
    if cap_ms < 2 {
        return Err("cap_ms must be at least 2");
    }
    if duration_ms == 0 {
        return Ok(Vec::new());
    }
    if duration_ms <= cap_ms {
        return Ok(vec![duration_ms]);
    }

    let mut candidates: Vec<u32> = candidate_points_ms
        .iter()
        .copied()
        .filter(|point| *point > 0 && *point < duration_ms)
        .collect();
    candidates.sort_unstable();
    candidates.dedup();

    let total_chunks = duration_ms.div_ceil(cap_ms);
    if total_chunks > MAX_CHUNKS {
        return Err("chunk count exceeds safety limit");
    }
    let mut endpoints = Vec::with_capacity(total_chunks as usize);
    let mut chunk_start_ms: u64 = 0;
    let duration = u64::from(duration_ms);
    let cap = u64::from(cap_ms);

    for step in 0..(total_chunks - 1) {
        let chunks_left = u64::from(total_chunks - step);
        let remaining_ms = duration - chunk_start_ms;
        let ideal_len = remaining_ms / chunks_left;
        let target_ms = chunk_start_ms + ideal_len;

        let hard_high = chunk_start_ms + cap;
        let max_tail = (chunks_left - 1) * cap;
        let hard_low = (chunk_start_ms + 1).max(duration.saturating_sub(max_tail));

        let slack = (cap - ideal_len).min(ideal_len / 2);
        let low = hard_low.max(target_ms.saturating_sub(slack));
        let high = hard_high.min(target_ms + slack);

        let chunk_end_ms = candidates
            .iter()
            .copied()
            .map(u64::from)
            .filter(|point| *point >= low && *point <= high)
            .min_by_key(|point| (point.abs_diff(target_ms), *point))
            .unwrap_or(target_ms);

        endpoints.push(chunk_end_ms as u32);
        chunk_start_ms = chunk_end_ms;
    }

    endpoints.push(duration_ms);
    Ok(endpoints)
}

/// Compute the dBFS of a block of samples using f64 accumulation.
fn compute_dbfs(samples: &[f32]) -> f32 {
    let mut acc = DbfsAccumulator::new();
    for &sample in samples {
        acc.push_sample(f64::from(sample));
    }
    acc.finalize()
}

/// Find bounded chunk end timestamps in milliseconds, preferring useful silence points.
#[pyfunction]
#[pyo3(signature = (file_path, min_silence_ms, silence_thresh_db, max_duration_ms))]
fn get_split_timestamps(
    file_path: &str,
    min_silence_ms: u32,
    silence_thresh_db: f32,
    max_duration_ms: u32,
) -> PyResult<Vec<u32>> {
    if max_duration_ms < 2 {
        return Err(PyValueError::new_err("max_duration_ms must be at least 2"));
    }

    let file = File::open(file_path)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to open file: {}", e)))?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    // Hint extension to help symphonia
    if let Some(ext) = file_path.rsplit('.').next() {
        hint.with_extension(ext);
    }

    let meta_opts: MetadataOptions = Default::default();
    let fmt_opts: FormatOptions = Default::default();

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, fmt_opts, meta_opts)
        .map_err(|e| PyRuntimeError::new_err(format!("Unsupported format: {}", e)))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| PyRuntimeError::new_err("No audio track found"))?;

    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| PyRuntimeError::new_err("Audio codec parameters are missing"))?;
    let sample_rate = validate_sample_rate(audio_params.sample_rate.unwrap_or(16_000) as usize)
        .map_err(PyValueError::new_err)?;

    let dec_opts: AudioDecoderOptions = Default::default();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &dec_opts)
        .map_err(|e| PyRuntimeError::new_err(format!("Unsupported codec: {}", e)))?;

    let mut samples = Vec::<f32>::new();

    // We will process audio in ~10ms windows (clamped to at least 1 sample for low rates).
    let window_size_samples = (sample_rate / 100).max(1);
    let mut current_window = Vec::with_capacity(window_size_samples);

    let mut current_ms: f64 = 0.0;

    let mut silence_start_ms: Option<f64> = None;
    let mut silence_points = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break; // End of file
            }
            Err(e) => {
                return Err(PyRuntimeError::new_err(format!(
                    "Failed to read audio packet: {e}"
                )));
            }
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::DecodeError(e)) => {
                return Err(PyRuntimeError::new_err(format!(
                    "Failed to decode audio packet: {e}"
                )));
            }
            Err(e) => {
                return Err(PyRuntimeError::new_err(format!(
                    "Failed to decode audio: {e}"
                )));
            }
        };

        let channels = decoded.num_planes();
        if channels == 0 {
            continue;
        }
        decoded.copy_to_vec_interleaved(&mut samples);

        // Process samples in windows
        for chunk in samples.chunks(channels) {
            // Mix down to mono
            let mono: f32 = chunk.iter().sum::<f32>() / channels as f32;
            current_window.push(mono);

            if current_window.len() >= window_size_samples {
                let dbfs = compute_dbfs(&current_window);
                let window_ms = (current_window.len() as f64 / sample_rate as f64) * 1000.0;

                if dbfs <= silence_thresh_db {
                    if silence_start_ms.is_none() {
                        silence_start_ms = Some(current_ms);
                    }
                } else {
                    // Sound detected! Check if we had a long enough silence to split.
                    if let Some(start) = silence_start_ms {
                        let silence_duration = current_ms - start;
                        if silence_duration >= min_silence_ms as f64 {
                            // We found a valid split point (the middle of the silence)
                            let split_point = start + (silence_duration / 2.0);

                            silence_points.push(split_point as u32);
                        }
                    }
                    silence_start_ms = None;
                }

                current_ms += window_ms;
                current_window.clear();
            }
        }
    }

    if !current_ms.is_finite() || current_ms < 0.0 || current_ms > f64::from(u32::MAX) {
        return Err(PyValueError::new_err(
            "decoded audio duration is outside supported range",
        ));
    }

    bounded_chunk_endpoints(&silence_points, current_ms as u32, max_duration_ms)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (file_path))]
fn get_audio_dbfs(file_path: &str) -> PyResult<f32> {
    let file = File::open(file_path)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to open file: {}", e)))?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = file_path.rsplit('.').next() {
        hint.with_extension(ext);
    }

    let meta_opts: MetadataOptions = Default::default();
    let fmt_opts: FormatOptions = Default::default();

    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, fmt_opts, meta_opts)
        .map_err(|e| PyRuntimeError::new_err(format!("Unsupported format: {}", e)))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| PyRuntimeError::new_err("No audio track found"))?;

    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| PyRuntimeError::new_err("Audio codec parameters are missing"))?;
    let dec_opts: AudioDecoderOptions = Default::default();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &dec_opts)
        .map_err(|e| PyRuntimeError::new_err(format!("Unsupported codec: {}", e)))?;

    let mut samples = Vec::<f32>::new();
    let mut dbfs_acc = DbfsAccumulator::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => {
                return Err(PyRuntimeError::new_err(format!(
                    "Failed to read audio packet: {e}"
                )));
            }
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::DecodeError(e)) => {
                return Err(PyRuntimeError::new_err(format!(
                    "Failed to decode audio packet: {e}"
                )));
            }
            Err(e) => {
                return Err(PyRuntimeError::new_err(format!(
                    "Failed to decode audio: {e}"
                )));
            }
        };

        let channels = decoded.num_planes();
        if channels == 0 {
            continue;
        }
        decoded.copy_to_vec_interleaved(&mut samples);

        for chunk in samples.chunks(channels) {
            let mono = chunk.iter().map(|&s| f64::from(s)).sum::<f64>() / channels as f64;
            dbfs_acc.push_sample(mono);
        }
    }

    Ok(dbfs_acc.finalize())
}

#[pymodule]
fn scribe_audio_core(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(get_split_timestamps, m)?)?;
    m.add_function(wrap_pyfunction!(get_audio_dbfs, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DbfsAccumulator, bounded_chunk_endpoints, validate_sample_rate};

    #[test]
    fn validates_sample_rate_and_caps_total_chunks() {
        assert!(validate_sample_rate(0).is_err());
        assert!(validate_sample_rate(1_000_000).is_err());
        assert_eq!(validate_sample_rate(16_000), Ok(16_000));
        assert_eq!(validate_sample_rate(768_000), Ok(768_000));
        assert!(bounded_chunk_endpoints(&[], u32::MAX, 2).is_err());
    }

    #[test]
    fn balances_chunks_without_silence() {
        assert_eq!(
            bounded_chunk_endpoints(&[], 130_000, 60_000),
            Ok(vec![43_333, 86_666, 130_000])
        );
    }

    #[test]
    fn prefers_useful_silence_and_ignores_invalid_points() {
        assert_eq!(
            bounded_chunk_endpoints(
                &[5_000, 40_000, 90_000, 130_000, 130_000, 140_000],
                130_000,
                60_000,
            ),
            Ok(vec![40_000, 90_000, 130_000])
        );
    }

    #[test]
    fn avoids_tiny_tail_chunks_on_boundary_durations() {
        let cap_ms = 539_150;
        assert_eq!(
            bounded_chunk_endpoints(&[], 539_751, cap_ms),
            Ok(vec![269_875, 539_751])
        );
        assert_eq!(
            bounded_chunk_endpoints(&[], 540_150, cap_ms),
            Ok(vec![270_075, 540_150])
        );
        assert_eq!(
            bounded_chunk_endpoints(&[], 1_078_301, cap_ms),
            Ok(vec![359_433, 718_867, 1_078_301])
        );
        assert_eq!(
            bounded_chunk_endpoints(&[], 1_078_305, cap_ms),
            Ok(vec![359_435, 718_870, 1_078_305])
        );
    }

    #[test]
    fn rejects_cap_below_two() {
        assert!(bounded_chunk_endpoints(&[1], 3, 0).is_err());
        assert!(bounded_chunk_endpoints(&[1], 3, 1).is_err());
        assert_eq!(bounded_chunk_endpoints(&[1], 3, 2), Ok(vec![1, 3]));
    }

    #[test]
    fn sixty_minute_tone_dbfs_does_not_drift() {
        // 60 minutes at 48 kHz = 172,800,000 samples of a -20.00 dBFS 440 Hz sine.
        let sample_rate = 48_000_u64;
        let total_samples = 60 * 60 * sample_rate;
        let amplitude = 10_f64.powf(-20.0 / 20.0) * std::f64::consts::SQRT_2;
        // 440 Hz at 48,000 Hz has an exact period of 1,200 samples (11 cycles).
        let period_len = 1_200_usize;
        let mut period = Vec::with_capacity(period_len);
        for i in 0..period_len {
            let phase = 2.0 * std::f64::consts::PI * 440.0 * (i as f64) / (sample_rate as f64);
            // Quantize through f32 to mirror decoded PCM f32 frames.
            period.push((amplitude * phase.sin()) as f32);
        }

        let mut acc = DbfsAccumulator::new();
        let repeats = total_samples / period_len as u64;
        for _ in 0..repeats {
            for &sample in &period {
                acc.push_sample(f64::from(sample));
            }
        }
        let dbfs = acc.finalize();
        assert!(
            (dbfs - (-20.0)).abs() <= 0.01,
            "expected -20.00 +/- 0.01 dBFS, got {dbfs}"
        );
    }
}
