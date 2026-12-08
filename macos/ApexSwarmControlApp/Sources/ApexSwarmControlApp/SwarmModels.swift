import Foundation
import SwiftUI

enum SwarmMemberState: String, Codable, CaseIterable {
    case working
    case waiting
    case stopped
    case done
    case error
    case killed

    var label: String {
        switch self {
        case .working: return L("Trabajando", "Working")
        case .waiting: return L("Esperando", "Waiting")
        case .stopped: return L("Detenido", "Stopped")
        case .done: return L("Completado", "Done")
        case .error: return "Error"
        case .killed: return L("Terminado", "Terminated")
        }
    }

    var color: Color {
        switch self {
        case .working: return ApexTheme.ok
        case .waiting: return ApexTheme.accent
        case .stopped: return ApexTheme.warn
        case .done: return Color(red: 0.30, green: 0.85, blue: 0.65)
        case .error: return ApexTheme.err
        case .killed: return ApexTheme.textMuted
        }
    }
}

struct SwarmMember: Identifiable, Codable, Equatable {
    var id: String { name }
    var name: String
    var role: String
    var model: String
    var workspace_mode: String
    var workspace_path: String
    var branch: String
    var state: String
    var added_by: String
    var brief: String
    var active_tool: String
    var tokens: Int
    var wall_sec: Double
    var merged: Bool
    var created_at: String
    var updated_at: String

    var memberState: SwarmMemberState {
        SwarmMemberState(rawValue: state) ?? .waiting
    }

    var shortModelBadge: String {
        switch model {
        case "apex-swarm-max": return "MAX"
        case "apex-swarm-fast": return "FAST"
        default: return "AUTO"
        }
    }
}

struct SwarmBoardPost: Identifiable, Codable, Equatable {
    var id: String
    var author: String
    var mentions: [String]
    var content: String
    var kind: String
    var ts: String
}

struct SwarmWorkGroup: Identifiable, Codable, Equatable {
    var id: String
    var title: String
    var status: String
    var owner: String
    var progress: Double
    var summary: String
    var updated_at: String

    var statusLabel: String {
        switch status {
        case "pending": return L("Pendiente", "Pending")
        case "in_progress": return L("En curso", "In Progress")
        case "verified": return L("Verificado", "Verified")
        case "done": return L("Hecho", "Done")
        case "blocked": return L("Bloqueado", "Blocked")
        default: return status
        }
    }

    var statusColor: Color {
        switch status {
        case "verified", "done": return ApexTheme.ok
        case "in_progress": return ApexTheme.accent
        case "blocked": return ApexTheme.err
        default: return ApexTheme.textMuted
        }
    }
}

struct SwarmTimelineSnapshot: Identifiable, Codable, Equatable {
    var id: String
    var caption: String
    var author: String
    var image_path: String
    var ts: String
}

struct SwarmSessionModel: Identifiable, Codable, Equatable {
    var id: String
    var title: String
    var goal: String
    var status: String
    var backend: String
    var workspace_path: String
    var base_branch: String
    var default_worker_model: String
    var max_workers: Int
    var members: [SwarmMember]
    var posts: [SwarmBoardPost]
    var groups: [SwarmWorkGroup]
    var timeline: [SwarmTimelineSnapshot]
    var created_at: String
    var updated_at: String

    var workingCount: Int {
        members.filter { $0.memberState == .working }.count
    }

    var waitingCount: Int {
        members.filter { $0.memberState == .waiting }.count
    }

    var activeWorkerCount: Int {
        members.filter { $0.name != "coordinator" && $0.memberState != .killed && $0.memberState != .done }.count
    }

    var freeWorkerSlots: Int {
        max(0, max_workers - activeWorkerCount)
    }

    var totalTokens: Int {
        members.reduce(0) { $0 + $1.tokens }
    }
}

struct SwarmListRow: Identifiable, Codable, Equatable {
    var id: String
    var title: String
    var goal: String
    var status: String
    var backend: String
    var workspace_path: String
    var member_count: Int
    var working_count: Int
    var post_count: Int
    var created_at: String
    var updated_at: String
}

struct SwarmAgentLogEntry: Identifiable, Equatable {
    enum Kind: String {
        case thought
        case message
        case tool
        case system
        case error
    }

    var id: UUID = UUID()
    var ts: Date = Date()
    var kind: Kind
    var title: String
    var body: String
}
