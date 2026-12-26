import AVFoundation

final class AudioCapture {
  private let engine = AVAudioEngine()
  private let onChunk: (String) -> Void
  private let onError: (String) -> Void
  private let lock = NSRecursiveLock()
  private let recoveryQueue = DispatchQueue(label: "expo.modules.stityaudio.recovery")
  private var pending = Data()
  private var chunkBytes = 0
  private var captureRate = 0.0
  private var hasPlayer = false
  private var playerRefused = false
  private var configurationObserver: NSObjectProtocol?

  private(set) var isRunning = false

  /// The engine stopped and restarted by itself; anything a player had scheduled is gone.
  var onEngineReset: (() -> Void)?

  var isEngineRunning: Bool { engine.isRunning }

  init(onChunk: @escaping (String) -> Void, onError: @escaping (String) -> Void) {
    self.onChunk = onChunk
    self.onError = onError
  }

  deinit {
    if let configurationObserver {
      NotificationCenter.default.removeObserver(configurationObserver)
    }
  }

  func start(sampleRate: Double, chunkSamples: Int) throws {
    guard !isRunning else { return }
    try lock.withLock {
      captureRate = sampleRate
      chunkBytes = chunkSamples * MemoryLayout<Int16>.size
      pending.removeAll(keepingCapacity: true)
      try startEngine()
      isRunning = true
    }
  }

  func stop() {
    guard isRunning else { return }
    lock.withLock {
      engine.inputNode.removeTap(onBus: 0)
      engine.stop()
      pending.removeAll()
      isRunning = false
    }
  }

  /// Connects a player to the running engine. The first time, the engine restarts with an output,
  /// which costs a moment of capture, so it happens only once speech is really played.
  func connect(_ node: AVAudioPlayerNode, format: AVAudioFormat) throws {
    try lock.withLock {
      guard isRunning, engine.isRunning, !playerRefused else { throw CaptureError.notRunning }
      if hasPlayer {
        guard node.outputFormat(forBus: 0) != format else { return }
        engine.disconnectNodeOutput(node)
        engine.connect(node, to: engine.mainMixerNode, format: format)
        return
      }

      engine.inputNode.removeTap(onBus: 0)
      engine.stop()
      engine.attach(node)
      engine.connect(node, to: engine.mainMixerNode, format: format)
      do {
        try startEngine()
        hasPlayer = true
        observeConfiguration()
      } catch {
        playerRefused = true
        engine.detach(node)
        engine.disconnectNodeInput(engine.outputNode)
        restartOrReport()
        throw error
      }
    }
  }

  /// A player node raises an exception when it plays on a stopped engine.
  func whileRunning(_ body: () -> Void) throws {
    try lock.withLock {
      guard isRunning, engine.isRunning else { throw CaptureError.notRunning }
      body()
    }
  }

  // With an output connected, a route change can alter the hardware format, and the engine then
  // stops itself. The notification arrives on the engine's own thread, which must not restart it.
  private func observeConfiguration() {
    configurationObserver = NotificationCenter.default.addObserver(
      forName: .AVAudioEngineConfigurationChange,
      object: engine,
      queue: nil
    ) { [weak self] _ in
      self?.recoveryQueue.async { self?.recover() }
    }
  }

  private func recover() {
    let wasReset = lock.withLock { () -> Bool in
      guard isRunning, !engine.isRunning else { return false }
      engine.inputNode.removeTap(onBus: 0)
      restartOrReport()
      return true
    }
    if wasReset {
      onEngineReset?()
    }
  }

  private func restartOrReport() {
    do {
      try startEngine()
    } catch {
      isRunning = false
      onError(error.localizedDescription)
    }
  }

  private func startEngine() throws {
    let input = engine.inputNode
    try input.setVoiceProcessingEnabled(true)

    let inputFormat = input.outputFormat(forBus: 0)
    guard
      let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: captureRate,
        channels: 1,
        interleaved: true
      ),
      let converter = AVAudioConverter(from: inputFormat, to: targetFormat)
    else {
      throw CaptureError.unsupportedFormat
    }

    let tapFrames = AVAudioFrameCount(inputFormat.sampleRate / 10)
    input.installTap(onBus: 0, bufferSize: tapFrames, format: inputFormat) { [weak self] buffer, _ in
      self?.process(buffer, converter: converter, targetFormat: targetFormat)
    }

    engine.prepare()
    do {
      try engine.start()
    } catch {
      input.removeTap(onBus: 0)
      throw error
    }
  }

  private func process(
    _ buffer: AVAudioPCMBuffer,
    converter: AVAudioConverter,
    targetFormat: AVAudioFormat
  ) {
    let ratio = targetFormat.sampleRate / buffer.format.sampleRate
    let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 1
    guard let output = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
      return
    }

    var consumed = false
    var error: NSError?
    converter.convert(to: output, error: &error) { _, status in
      if consumed {
        status.pointee = .noDataNow
        return nil
      }
      consumed = true
      status.pointee = .haveData
      return buffer
    }
    guard error == nil, let samples = output.int16ChannelData else { return }

    pending.append(
      Data(bytes: samples[0], count: Int(output.frameLength) * MemoryLayout<Int16>.size))
    while pending.count >= chunkBytes {
      let chunk = pending.prefix(chunkBytes)
      pending.removeFirst(chunkBytes)
      onChunk(chunk.base64EncodedString())
    }
  }

  enum CaptureError: Error {
    case unsupportedFormat
    case notRunning
  }
}
