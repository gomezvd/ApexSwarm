import AVFoundation
import Foundation
import SwiftUI

/// Native macOS local voice dictation controller (16 kHz mono PCM WAV -> POST /v1/audio/transcriptions).
/// Captures audio privately on-device with zero ffmpeg dependency and uploads only to localhost.
@MainActor
final class VoiceDictationManager: ObservableObject {
    @Published private(set) var isRecording: Bool = false
    @Published private(set) var isTranscribing: Bool = false
    @Published private(set) var elapsedSeconds: Int = 0

    private var recorder: AVAudioRecorder? = nil
    private var recordingURL: URL? = nil
    private var elapsedTimer: Timer? = nil
    private var recordingStart: Date? = nil
    private var activeProxyBaseURL: String = ""
    private var onTranscriptCallback: ((String) -> Void)? = nil
    private var onErrorCallback: ((String) -> Void)? = nil

    var formattedElapsed: String {
        let m = elapsedSeconds / 60
        let s = elapsedSeconds % 60
        return String(format: "%d:%02d", m, s)
    }

    func toggle(
        proxyBaseURL: String,
        scratchDir: URL,
        onTranscript: @escaping (String) -> Void,
        onError: @escaping (String) -> Void
    ) {
        if isTranscribing { return }
        if isRecording {
            stopAndTranscribe()
            return
        }
        activeProxyBaseURL = proxyBaseURL
        onTranscriptCallback = onTranscript
        onErrorCallback = onError

        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        switch status {
        case .authorized:
            startRecording(scratchDir: scratchDir)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if granted {
                        self.startRecording(scratchDir: scratchDir)
                    } else {
                        self.onErrorCallback?(L(
                            "Permiso de micrófono denegado. Actívalo en Ajustes del Sistema > Privacidad y Seguridad > Micrófono.",
                            "Microphone permission denied. Enable it in System Settings > Privacy & Security > Microphone."
                        ))
                    }
                }
            }
        case .denied, .restricted:
            onError(L(
                "Permiso de micrófono denegado. Actívalo en Ajustes del Sistema > Privacidad y Seguridad > Micrófono.",
                "Microphone permission denied. Enable it in System Settings > Privacy & Security > Microphone."
            ))
        @unknown default:
            onError(L("Micrófono no disponible en este equipo.", "Microphone unavailable on this Mac."))
        }
    }

    private func startRecording(scratchDir: URL) {
        do {
            try FileManager.default.createDirectory(at: scratchDir, withIntermediateDirectories: true)
            let wavURL = scratchDir.appendingPathComponent("voice_\(UUID().uuidString.prefix(8)).wav")
            let settings: [String: Any] = [
                AVFormatIDKey: Int(kAudioFormatLinearPCM),
                AVSampleRateKey: 16000.0,
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsFloatKey: false,
            ]
            let rec = try AVAudioRecorder(url: wavURL, settings: settings)
            rec.prepareToRecord()
            guard rec.record() else {
                onErrorCallback?(L("No se pudo iniciar la grabación de micrófono.", "Could not start microphone recording."))
                return
            }
            recorder = rec
            recordingURL = wavURL
            recordingStart = Date()
            elapsedSeconds = 0
            isRecording = true

            elapsedTimer?.invalidate()
            elapsedTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.isRecording, let start = self.recordingStart else { return }
                    let sec = Int(Date().timeIntervalSince(start))
                    self.elapsedSeconds = sec
                    if sec >= 120 {
                        self.stopAndTranscribe()
                    }
                }
            }
        } catch {
            onErrorCallback?(L(
                "Error iniciando grabación: \(error.localizedDescription)",
                "Failed to start recording: \(error.localizedDescription)"
            ))
        }
    }

    func stopAndTranscribe() {
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        recorder?.stop()
        recorder = nil
        isRecording = false
        elapsedSeconds = 0

        guard let wavURL = recordingURL else { return }
        recordingURL = nil

        guard let audioData = try? Data(contentsOf: wavURL), audioData.count > 100 else {
            try? FileManager.default.removeItem(at: wavURL)
            onErrorCallback?(L("No se capturó audio suficiente.", "Not enough audio captured."))
            return
        }
        try? FileManager.default.removeItem(at: wavURL)

        let baseURL = activeProxyBaseURL
        let onTranscript = onTranscriptCallback
        let onError = onErrorCallback
        isTranscribing = true

        Task { [weak self] in
            defer {
                Task { @MainActor [weak self] in
                    self?.isTranscribing = false
                }
            }
            guard let endpoint = URL(string: "\(baseURL)/v1/audio/transcriptions") else {
                onError?(L("URL del servidor STT inválida.", "Invalid local STT server URL."))
                return
            }
            let boundary = "ApexSwarmVoice-\(UUID().uuidString)"
            var body = Data()
            func appendField(_ name: String, _ value: String) {
                body.append("--\(boundary)\r\n".data(using: .utf8)!)
                body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
                body.append("\(value)\r\n".data(using: .utf8)!)
            }
            appendField("model", "cohere-transcribe-2.0-nano")
            appendField("language", "auto")
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"file\"; filename=\"dictation.wav\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: audio/wav\r\n\r\n".data(using: .utf8)!)
            body.append(audioData)
            body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)

            var req = URLRequest(url: endpoint)
            req.httpMethod = "POST"
            req.timeoutInterval = 65
            req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
            req.httpBody = body

            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                guard let http = resp as? HTTPURLResponse else {
                    onError?(L("Sin respuesta del servicio local de dictado.", "No response from local dictation service."))
                    return
                }
                if http.statusCode == 503 || http.statusCode == 404 {
                    onError?(L(
                        "Dictado local no disponible (/v1/audio/transcriptions). Comprueba que el motor está iniciado y mlx-audio instalado.",
                        "Local dictation unavailable (/v1/audio/transcriptions). Ensure the engine is running and mlx-audio is installed."
                    ))
                    return
                }
                guard http.statusCode == 200 else {
                    let detail = String(data: data, encoding: .utf8)?.prefix(180) ?? ""
                    onError?(L("Error de transcripción (HTTP \(http.statusCode)): \(detail)", "Transcription error (HTTP \(http.statusCode)): \(detail)"))
                    return
                }
                if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let text = (obj["text"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) {
                    if text.isEmpty {
                        onError?(L("No se detectó voz en la grabación.", "No speech detected in recording."))
                    } else {
                        onTranscript?(text)
                    }
                } else {
                    onError?(L("Respuesta inválida del motor de dictado.", "Invalid response from dictation engine."))
                }
            } catch {
                onError?(L(
                    "No se pudo conectar con el dictado local: \(error.localizedDescription)",
                    "Could not connect to local dictation: \(error.localizedDescription)"
                ))
            }
        }
    }
}
