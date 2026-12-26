import AVFoundation

/// Plays synthesized speech through the capture engine, so its voice processing cancels it from
/// the microphone. All state is confined to `queue`.
final class SpeechAudioPlayer {
  private final class Utterance {
    let id: String
    var format: AVAudioFormat?
    var pendingBuffers = 0
    var playedMs = 0.0
    var isLast = false
    var hasFailed = false

    init(id: String) {
      self.id = id
    }
  }

  private let capture: AudioCapture
  private let onFinished: (String) -> Void
  private let onFailed: (String, Double, String) -> Void
  private let queue = DispatchQueue(label: "expo.modules.stityaudio.playback")
  private let node = AVAudioPlayerNode()
  private var utterance: Utterance?

  init(
    capture: AudioCapture,
    onFinished: @escaping (String) -> Void,
    onFailed: @escaping (String, Double, String) -> Void
  ) {
    self.capture = capture
    self.onFinished = onFinished
    self.onFailed = onFailed
    capture.onEngineReset = { [weak self] in
      self?.queue.async { self?.fail("The audio engine was reset") }
    }
  }

  func play(utteranceId: String, data: String, sampleRate: Double, last: Bool) {
    queue.async { [weak self] in
      self?.enqueue(utteranceId: utteranceId, data: data, sampleRate: sampleRate, last: last)
    }
  }

  func stop() {
    queue.async { [weak self] in
      self?.reset()
    }
  }

  private func enqueue(utteranceId: String, data: String, sampleRate: Double, last: Bool) {
    let current: Utterance
    if let utterance, utterance.id == utteranceId {
      current = utterance
    } else {
      reset()
      current = Utterance(id: utteranceId)
      utterance = current
    }
    guard !current.hasFailed else { return }
    current.isLast = last

    do {
      if let buffer = try Self.makeBuffer(data, sampleRate: sampleRate) {
        try schedule(buffer, for: current)
      }
    } catch {
      fail("\(error)")
      return
    }
    finishIfDone(current)
  }

  private func schedule(_ buffer: AVAudioPCMBuffer, for current: Utterance) throws {
    if current.format == nil {
      try capture.connect(node, format: buffer.format)
      node.stop()
      current.format = buffer.format
    }
    guard current.format == buffer.format else { throw PlaybackError.formatChanged }

    let lengthMs = Double(buffer.frameLength) / buffer.format.sampleRate * 1000
    try capture.whileRunning {
      node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
        // Stopping the node from its own callback deadlocks, so the callback only hops queues.
        self?.queue.async { self?.bufferPlayed(lengthMs, for: current) }
      }
      node.play()
    }
    current.pendingBuffers += 1
  }

  // The callback also fires for buffers dropped by a stop, which must not count as heard.
  private func bufferPlayed(_ lengthMs: Double, for current: Utterance) {
    guard utterance === current, !current.hasFailed else { return }
    guard capture.isEngineRunning else {
      fail("The audio engine stopped")
      return
    }
    current.pendingBuffers -= 1
    current.playedMs += lengthMs
    finishIfDone(current)
  }

  private func finishIfDone(_ current: Utterance) {
    guard utterance === current, current.isLast, current.pendingBuffers == 0 else { return }
    utterance = nil
    onFinished(current.id)
  }

  private func fail(_ message: String) {
    guard let current = utterance, !current.hasFailed else { return }
    current.hasFailed = true
    if current.format != nil {
      node.stop()
    }
    onFailed(current.id, current.playedMs, message)
  }

  private func reset() {
    let wasConnected = utterance?.format != nil
    utterance = nil
    if wasConnected {
      node.stop()
    }
  }

  private static func makeBuffer(_ base64: String, sampleRate: Double) throws -> AVAudioPCMBuffer? {
    guard let pcm = Data(base64Encoded: base64) else { throw PlaybackError.invalidAudio }
    let frames = pcm.count / MemoryLayout<Int16>.size
    guard frames > 0 else { return nil }
    guard
      sampleRate > 0,
      let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
      let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)),
      let samples = buffer.floatChannelData?[0]
    else { throw PlaybackError.invalidAudio }

    pcm.withUnsafeBytes { bytes in
      for index in 0..<frames {
        let value = bytes.loadUnaligned(
          fromByteOffset: index * MemoryLayout<Int16>.size, as: Int16.self)
        samples[index] = Float(Int16(littleEndian: value)) / 32768
      }
    }
    buffer.frameLength = AVAudioFrameCount(frames)
    return buffer
  }

  enum PlaybackError: Error {
    case invalidAudio
    case formatChanged
  }
}
