import SwiftUI

extension Color {
    /// Parse a `#RRGGBB` hex string safely into a SwiftUI `Color`.
    init(apexHex: String) {
        let cleaned = apexHex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var rgb: UInt64 = 0
        guard Scanner(string: cleaned).scanHexInt64(&rgb), cleaned.count == 6 else {
            self = ApexTheme.accent
            return
        }
        let r = Double((rgb >> 16) & 0xFF) / 255.0
        let g = Double((rgb >> 8) & 0xFF) / 255.0
        let b = Double(rgb & 0xFF) / 255.0
        self = Color(red: r, green: g, blue: b)
    }
}

/// Human-first native SwiftUI panel for managing Projects and remembered project notes.
struct ProjectsSheetView: View {
    @ObservedObject var controller: StackController
    @Environment(\.dismiss) private var dismiss

    @State private var selectedProjectId: String? = nil
    @State private var showCreateForm: Bool = false
    @State private var newName: String = ""
    @State private var newClient: String = ""
    @State private var newInstructions: String = ""
    @State private var newColor: String = "#6366f1"
    @State private var editInstructions: String = ""
    @State private var newNoteText: String = ""
    @State private var showDeleteConfirm: Bool = false

    private let colorPalette: [String] = ["#6366f1", "#3b82f6", "#10b981", "#f59e0b", "#ec4899", "#ef4444"]

    private var selectedProject: ApexProject? {
        if let sid = selectedProjectId, let found = controller.projects.first(where: { $0.id == sid }) {
            return found
        }
        return controller.activeProject ?? controller.projects.first
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "folder.fill")
                    .foregroundColor(ApexTheme.accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L("Proyectos y Memoria", "Projects & Memory"))
                        .font(.system(size: 15, weight: .bold))
                        .foregroundColor(ApexTheme.textPrimary)
                    Text(L("Organiza instrucciones y notas por proyecto o cliente sin configuración técnica.", "Organize instructions and notes per project or client with zero technical setup."))
                        .font(.system(size: 11.5))
                        .foregroundColor(ApexTheme.textSecondary)
                }
                Spacer()
                Button(action: { showCreateForm.toggle() }) {
                    Label(L("Nuevo proyecto", "New project"), systemImage: "plus")
                        .font(.system(size: 12, weight: .semibold))
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)

                Button(action: { dismiss() }) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 16))
                        .foregroundColor(ApexTheme.textMuted)
                }
                .buttonStyle(.plain)
            }
            .padding(14)
            .background(ApexTheme.surface1)

            Divider().background(ApexTheme.hairline)

            if showCreateForm {
                createProjectForm
                Divider().background(ApexTheme.hairline)
            }

            HStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(L("TUS PROYECTOS", "YOUR PROJECTS"))
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(ApexTheme.textMuted)
                        .padding(.horizontal, 10)
                        .padding(.top, 10)

                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 4) {
                            Button(action: {
                                controller.selectProject(nil)
                                selectedProjectId = nil
                            }) {
                                HStack(spacing: 8) {
                                    Image(systemName: "bubble.left.and.bubble.right")
                                        .font(.system(size: 11))
                                        .foregroundColor(ApexTheme.textSecondary)
                                    Text(L("Sin proyecto (chat libre)", "No project (free chat)"))
                                        .font(.system(size: 12, weight: controller.activeProjectId == nil ? .semibold : .regular))
                                        .foregroundColor(ApexTheme.textPrimary)
                                    Spacer()
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 7)
                                .background(
                                    RoundedRectangle(cornerRadius: 8)
                                        .fill(controller.activeProjectId == nil ? ApexTheme.accentSoft : Color.clear)
                                )
                            }
                            .buttonStyle(.plain)

                            ForEach(controller.projects) { proj in
                                Button(action: {
                                    selectedProjectId = proj.id
                                    editInstructions = proj.instructions
                                    controller.loadProjectMemories(projectId: proj.id)
                                }) {
                                    HStack(spacing: 8) {
                                        Circle()
                                            .fill(Color(apexHex: proj.color))
                                            .frame(width: 9, height: 9)
                                        VStack(alignment: .leading, spacing: 1) {
                                            Text(proj.name)
                                                .font(.system(size: 12, weight: selectedProject?.id == proj.id ? .semibold : .regular))
                                                .foregroundColor(ApexTheme.textPrimary)
                                                .lineLimit(1)
                                            if !proj.clientName.isEmpty {
                                                Text(proj.clientName)
                                                    .font(.system(size: 10))
                                                    .foregroundColor(ApexTheme.textMuted)
                                                    .lineLimit(1)
                                            }
                                        }
                                        Spacer()
                                        if controller.activeProjectId == proj.id {
                                            Image(systemName: "checkmark.circle.fill")
                                                .font(.system(size: 11))
                                                .foregroundColor(ApexTheme.ok)
                                        }
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 7)
                                    .background(
                                        RoundedRectangle(cornerRadius: 8)
                                            .fill(selectedProject?.id == proj.id ? ApexTheme.accentSoft : Color.clear)
                                    )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.horizontal, 6)
                        .padding(.bottom, 10)
                    }
                }
                .frame(width: 225)
                .background(ApexTheme.surface1)

                Divider().background(ApexTheme.hairline)

                if let proj = selectedProject {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            HStack(spacing: 8) {
                                Circle()
                                    .fill(Color(apexHex: proj.color))
                                    .frame(width: 11, height: 11)
                                Text(proj.name)
                                    .font(.system(size: 15, weight: .bold))
                                    .foregroundColor(ApexTheme.textPrimary)
                                if !proj.clientName.isEmpty {
                                    Text(proj.clientName)
                                        .font(.system(size: 11, weight: .medium))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 2)
                                        .background(Capsule().fill(ApexTheme.surface3))
                                        .foregroundColor(ApexTheme.textSecondary)
                                }
                                Spacer()
                                Button(action: {
                                    controller.selectProject(proj.id)
                                    dismiss()
                                }) {
                                    Text(L("Usar en Estudio", "Use in Studio"))
                                        .font(.system(size: 11.5, weight: .semibold))
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)

                                Button(role: .destructive, action: { showDeleteConfirm = true }) {
                                    Image(systemName: "trash")
                                        .font(.system(size: 12))
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .help(L("Eliminar proyecto", "Delete project"))
                            }

                            VStack(alignment: .leading, spacing: 6) {
                                Text(L("Instrucciones del proyecto", "Project instructions"))
                                    .font(.system(size: 11.5, weight: .semibold))
                                    .foregroundColor(ApexTheme.textSecondary)
                                TextEditor(text: $editInstructions)
                                    .font(.system(size: 12.5))
                                    .frame(height: 68)
                                    .padding(6)
                                    .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface2))
                                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(ApexTheme.hairlineStrong, lineWidth: 1))
                                HStack {
                                    Spacer()
                                    Button(L("Guardar instrucciones", "Save instructions")) {
                                        controller.updateProjectInstructions(projectId: proj.id, instructions: editInstructions)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                }
                            }

                            VStack(alignment: .leading, spacing: 6) {
                                Text(L("Añadir nota para recordar", "Add note to remember"))
                                    .font(.system(size: 11.5, weight: .semibold))
                                    .foregroundColor(ApexTheme.textSecondary)
                                HStack(spacing: 8) {
                                    TextField(L("Ej. Entregar informe final el 15 de mayo...", "E.g. Final report deadline is May 15..."), text: $newNoteText)
                                        .textFieldStyle(.roundedBorder)
                                        .onSubmit { submitNewNote(for: proj.id) }
                                    Button(L("Guardar", "Save")) {
                                        submitNewNote(for: proj.id)
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .controlSize(.small)
                                    .disabled(newNoteText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                }
                            }

                            VStack(alignment: .leading, spacing: 8) {
                                HStack {
                                    Text(L("Lo que ApexSwarm recuerda", "What ApexSwarm remembers"))
                                        .font(.system(size: 11.5, weight: .semibold))
                                        .foregroundColor(ApexTheme.textSecondary)
                                    Spacer()
                                    Text("\(controller.activeProjectMemories.count)")
                                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                        .foregroundColor(ApexTheme.textMuted)
                                }
                                if controller.activeProjectMemories.isEmpty {
                                    Text(L("Todavía no hay notas guardadas en este proyecto. Puedes añadir una arriba o decir «Recuerda que...» en el chat.", "No saved notes in this project yet. Add one above or say Remember that... in chat."))
                                        .font(.system(size: 12))
                                        .foregroundColor(ApexTheme.textMuted)
                                        .padding(10)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(RoundedRectangle(cornerRadius: 8).fill(ApexTheme.surface2))
                                } else {
                                    ForEach(controller.activeProjectMemories) { card in
                                        HStack(alignment: .top, spacing: 10) {
                                            VStack(alignment: .leading, spacing: 4) {
                                                Text(card.kindLabel)
                                                    .font(.system(size: 10, weight: .semibold))
                                                    .padding(.horizontal, 7)
                                                    .padding(.vertical, 2)
                                                    .background(Capsule().fill(ApexTheme.accentSoft))
                                                    .foregroundColor(ApexTheme.accentBright)
                                                Text(card.text)
                                                    .font(.system(size: 12.5))
                                                    .foregroundColor(ApexTheme.textPrimary)
                                                    .fixedSize(horizontal: false, vertical: true)
                                            }
                                            Spacer()
                                            Button(action: {
                                                controller.forgetProjectMemory(projectId: proj.id, itemId: card.id)
                                            }) {
                                                Image(systemName: "trash")
                                                    .font(.system(size: 11.5))
                                                    .foregroundColor(ApexTheme.err)
                                            }
                                            .buttonStyle(.plain)
                                            .help(L("Olvidar", "Forget"))
                                        }
                                        .padding(10)
                                        .background(RoundedRectangle(cornerRadius: 9).fill(ApexTheme.surface2))
                                        .overlay(RoundedRectangle(cornerRadius: 9).stroke(ApexTheme.hairline, lineWidth: 1))
                                    }
                                }
                            }
                        }
                        .padding(16)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(ApexTheme.surface0)
                    .alert(L("Eliminar proyecto", "Delete project"), isPresented: $showDeleteConfirm) {
                        Button(L("Cancelar", "Cancel"), role: .cancel) {}
                        Button(L("Eliminar", "Delete"), role: .destructive) {
                            controller.deleteProject(projectId: proj.id)
                            selectedProjectId = nil
                        }
                    } message: {
                        Text(L("Se eliminará permanentemente este proyecto y toda su memoria asociada.", "This project and all of its associated memory will be permanently deleted."))
                    }
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "folder.badge.plus")
                            .font(.system(size: 28))
                            .foregroundColor(ApexTheme.accent)
                        Text(L("Crea tu primer proyecto", "Create your first project"))
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundColor(ApexTheme.textPrimary)
                        Text(L("Agrupa chats, instrucciones y notas para cada cliente o iniciativa sin mezclar contexto.", "Group chats, instructions, and notes for each client or initiative without mixing context."))
                            .font(.system(size: 12))
                            .foregroundColor(ApexTheme.textSecondary)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 320)
                        Button(L("+ Nuevo proyecto", "+ New project")) {
                            showCreateForm = true
                        }
                        .buttonStyle(.borderedProminent)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(ApexTheme.surface0)
                }
            }
        }
        .frame(width: 740, height: 540)
        .background(ApexTheme.surface0)
        .onAppear {
            controller.refreshProjects()
            if let cur = selectedProject {
                selectedProjectId = cur.id
                editInstructions = cur.instructions
                controller.loadProjectMemories(projectId: cur.id)
            }
        }
    }

    private var createProjectForm: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                TextField(L("Nombre del proyecto (ej. Propuesta Banco España)", "Project name (e.g. Spain Bank Proposal)"), text: $newName)
                    .textFieldStyle(.roundedBorder)
                TextField(L("Cliente (opcional)", "Client (optional)"), text: $newClient)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 180)
            }
            TextField(L("Instrucciones opcionales (ej. Responde siempre en español formal)", "Optional instructions (e.g. Always reply in formal English)"), text: $newInstructions)
                .textFieldStyle(.roundedBorder)
            HStack(spacing: 8) {
                ForEach(colorPalette, id: \.self) { hex in
                    Circle()
                        .fill(Color(apexHex: hex))
                        .frame(width: 16, height: 16)
                        .overlay(Circle().stroke(Color.white, lineWidth: newColor == hex ? 2 : 0))
                        .onTapGesture { newColor = hex }
                }
                Spacer()
                Button(L("Cancelar", "Cancel")) { showCreateForm = false }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                Button(L("Crear proyecto", "Create project")) {
                    let name = newName.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !name.isEmpty else { return }
                    controller.createProject(name: name, clientName: newClient, instructions: newInstructions, color: newColor)
                    newName = ""
                    newClient = ""
                    newInstructions = ""
                    showCreateForm = false
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(newName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(12)
        .background(ApexTheme.surface2)
    }

    private func submitNewNote(for projectId: String) {
        let trimmed = newNoteText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        controller.addProjectMemoryNote(projectId: projectId, text: trimmed)
        newNoteText = ""
    }
}
