import Foundation

/// The helper owns this directory from staging until the machine has stopped.
struct VMWritableDisk {
    private let directory: URL
    var url: URL { directory.appendingPathComponent("disk.img") }

    init() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tldw-vz-" + UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700]
        )
    }

    func stage(_ spec: TemplateBootSpec) throws {
        let path: String
        switch spec {
        case .bundle(let bundle): path = bundle.rootfsPath
        case .rawDisk(let raw): path = raw.diskImagePath
        }
        let source = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        // A template may itself be read-only. Never mutate its permissions or attach it writable.
        guard try source.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw TemplateResolutionError.templateMissing
        }
        let files = FileManager.default
        try files.copyItem(at: source, to: url)
        guard try url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
            throw TemplateResolutionError.templateMissing
        }
        try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    func remove() throws {
        do {
            try FileManager.default.removeItem(at: directory)
        } catch CocoaError.fileNoSuchFile {
            return
        }
    }
}
