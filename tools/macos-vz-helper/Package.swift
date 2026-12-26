// swift-tools-version: 5.9
import Foundation
import PackageDescription

// The Python test runner creates this directory only after its first run.
let pythonCache = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("Tests/__pycache__")
let generatedTestFiles = FileManager.default.fileExists(atPath: pythonCache.path) ? ["__pycache__"] : []

let package = Package(
    name: "MacOSVZHelperDaemon",
    platforms: [
        .macOS(.v13),
    ],
    products: [
        .executable(name: "macos-vz-helper", targets: ["MacOSVZHelperDaemon"]),
    ],
    targets: [
        .executableTarget(
            name: "MacOSVZHelperDaemon",
            path: "Sources"
        ),
        .testTarget(
            name: "MacOSVZHelperDaemonTests",
            dependencies: ["MacOSVZHelperDaemon"],
            path: "Tests",
            // Python and shell integration tests run outside SwiftPM.
            exclude: [
                "TemplateFixtures",
                "failure_drill",
                "test_boot_stall.py",
                "test_failure_drill.py",
                "test_failure_orchestration.py",
                "test_failure_payload_cleanup.py",
                "test_failure_workflow_paths.py",
                "test_offline_installers.py",
                "test_vz_helperctl.py",
            ] + generatedTestFiles
        ),
    ]
)
