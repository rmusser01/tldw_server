import Darwin
import Foundation
import Testing
@testable import MacOSVZHelperDaemon

@Test func unixSocketServerHandlesPingRequest() throws {
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: HelperService()
    )

    let request = """
    {"operation":"ping","protocol_version":"1","request":{}}
    """.data(using: .utf8)!

    let responseData = try server.handleRequestData(request)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["protocol_version"] as? String == "1")
    #expect(json?["helper_version"] as? String == "0.1.0")
    #expect(json?["status"] as? String == "ok")
}

@Test func unixSocketServerHandlesCreateVMAndExecGuestRequests() throws {
    let registry = VMRegistry()
    let guestBridge = RecordingGuestBridge()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: guestBridge
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-route","template":"/tmp/template.img","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    let createResponseData = try server.handleRequestData(createRequest)
    let createJSON = try JSONSerialization.jsonObject(with: createResponseData) as? [String: Any]
    #expect(createJSON?["protocol_version"] as? String == "1")
    #expect(createJSON?["helper_version"] as? String == "0.1.0")
    #expect(createJSON?["vm_id"] as? String == "vm-route")
    #expect(createJSON?["state"] as? String == "running")

    let execRequest = """
    {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-route","argv":["/bin/echo","ok"],"cwd":"/workspace","timeout_sec":15.5}}
    """.data(using: .utf8)!
    let execResponseData = try server.handleRequestData(execRequest)
    let execJSON = try JSONSerialization.jsonObject(with: execResponseData) as? [String: Any]
    #expect(execJSON?["protocol_version"] as? String == "1")
    #expect(execJSON?["helper_version"] as? String == "0.1.0")
    #expect(execJSON?["exit_code"] as? Int == 0)
    #expect(execJSON?["stdout"] as? String == "ok\n")
    #expect(guestBridge.lastExec?.vmID == "vm-route")
    #expect(guestBridge.lastExec?.timeout == 15.5)
}

@Test(arguments: [
    (
        #"{"protocol_version":"2","request_id":"handshake","type":"handshake","vm_id":"vm-diagnostic","connection_token":"token-diagnostic"}"#,
        "guest_protocol_mismatch"
    ),
    (
        #"{"request_id":"handshake","type":"handshake","vm_id":"vm-diagnostic","connection_token":"token-diagnostic"}"#,
        "helper_internal_error"
    ),
    (
        #"{"protocol_version":2,"request_id":"handshake","type":"handshake","vm_id":"vm-diagnostic","connection_token":"token-diagnostic"}"#,
        "helper_internal_error"
    ),
    (
        #"{"protocol_version":"","request_id":"handshake","type":"handshake","vm_id":"vm-diagnostic","connection_token":"token-diagnostic"}"#,
        "helper_internal_error"
    ),
    (
        #"{"protocol_version":"1","request_id":"unknown","type":"protocol_mismatch"}"#,
        "helper_internal_error"
    ),
])
func unixSocketServerClassifiesRejectedGuestMessagesBeforeReadinessAndExec(
    guestMessage: String,
    expectedCode: String
) throws {
    let registry = VMRegistry()
    let sessions = VSockSessionManager()
    let channel = InMemoryVSockChannel()
    let bootDriver = RecordingBootDriver { vmID in
        #expect(registry.status(vmID: vmID)?.state == "booting")
        #expect(registry.status(vmID: vmID)?.healthy == false)
        sessions.prepareSession(
            vmID: vmID,
            connectionToken: "token-diagnostic",
            port: 1024,
            workspaceRoot: "/workspace"
        )
        #expect(sessions.accept(channel: channel, for: vmID))
        channel.push(json: guestMessage)
    }
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: bootDriver,
        guestBridge: VSockBridge(transport: sessions)
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: HelperService(registry: registry, vmManager: manager)
    )
    defer { sessions.removeSession(vmID: "vm-diagnostic") }

    let createRequest = Data(#"{"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-diagnostic","template":"/tmp/template.img","workspace_path":"/workspace","timeout_sec":0.1}}"#.utf8)
    let createResponse = try server.handleRequestData(createRequest)
    let createJSON = try #require(JSONSerialization.jsonObject(with: createResponse) as? [String: Any])

    #expect(createJSON["protocol_version"] as? String == "1")
    #expect(createJSON["error_code"] as? String == expectedCode)
    #expect(createJSON["state"] == nil)
    #expect(sessions.guestInfo(vmID: "vm-diagnostic") == nil)
    #expect(bootDriver.stoppedVMIDs == ["vm-diagnostic"])
    #expect(registry.status(vmID: "vm-diagnostic") == nil)

    #expect(throws: VSockSessionError.self) {
        try sessions.waitUntilGuestReady(vmID: "vm-diagnostic", timeoutSeconds: 0.1)
    }
    let guestExecRequest = Data(#"{"protocol_version":"1","request_id":"exec","type":"exec","argv":["/bin/echo","must-not-run"],"cwd":"/workspace","env":{},"timeout_sec":1}"#.utf8)
    do {
        _ = try sessions.sendExecRequest(vmID: "vm-diagnostic", requestData: guestExecRequest, timeoutSeconds: 0.1)
        Issue.record("rejected guest must not accept exec")
    } catch VSockSessionError.connectionNotReady(let vmID) {
        #expect(vmID == "vm-diagnostic")
    }

    let execRequest = Data(#"{"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-diagnostic","argv":["/bin/echo","must-not-run"],"cwd":"/workspace","timeout_sec":1}}"#.utf8)
    let execResponse = try server.handleRequestData(execRequest)
    let execJSON = try #require(JSONSerialization.jsonObject(with: execResponse) as? [String: Any])
    #expect(execJSON["error_code"] as? String == "guest_exec_not_implemented")
    #expect(execJSON["exit_code"] == nil)
    #expect(channel.writes.isEmpty)
}

@Test(arguments: [
    (
        #"{"protocol_version":"2","request_id":"REQUEST_ID","exit_code":0,"stdout":"untrusted","stderr":""}"#,
        "guest_protocol_mismatch"
    ),
    (
        #"{"protocol_version":"1","request_id":"wrong-request","exit_code":0,"stdout":"untrusted","stderr":""}"#,
        "helper_internal_error"
    ),
    (
        #"{"request_id":"REQUEST_ID","exit_code":0,"stdout":"untrusted","stderr":""}"#,
        "invalid_request"
    ),
])
func unixSocketServerClassifiesRejectedGuestExecResponses(guestResponse: String, expectedCode: String) throws {
    let transport = RecordingGuestTransport()
    transport.execResponseFactory = { payload in
        let requestID = payload["request_id"] as? String ?? ""
        return Data(guestResponse.replacingOccurrences(of: "REQUEST_ID", with: requestID).utf8)
    }
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: VSockBridge(transport: transport)
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: HelperService(registry: registry, vmManager: manager)
    )
    let createRequest = Data(#"{"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-exec-diagnostic","template":"/tmp/template.img","workspace_path":"/workspace"}}"#.utf8)
    let createResponse = try server.handleRequestData(createRequest)
    let createJSON = try #require(JSONSerialization.jsonObject(with: createResponse) as? [String: Any])
    #expect(createJSON["state"] as? String == "running")

    let execRequest = Data(#"{"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-diagnostic","argv":["/bin/echo","ok"],"cwd":"/workspace","timeout_sec":1}}"#.utf8)
    let execResponse = try server.handleRequestData(execRequest)
    let execJSON = try #require(JSONSerialization.jsonObject(with: execResponse) as? [String: Any])
    #expect(execJSON["error_code"] as? String == expectedCode)
    #expect(execJSON["exit_code"] == nil)
    #expect(execJSON["stdout"] == nil)
    #expect(execJSON["stderr"] == nil)
}

@Test func unixSocketServerRejectsMalformedExecGuestRequestShape() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: RecordingGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-exec-shape","template":"/tmp/template.img","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    _ = try server.handleRequestData(createRequest)

    let malformedRequests = [
        """
        {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-shape","argv":"/bin/echo","cwd":"/workspace","timeout_sec":15}}
        """,
        """
        {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-shape","argv":["/bin/echo",1],"cwd":"/workspace","timeout_sec":15}}
        """,
        """
        {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-shape","argv":["/bin/echo"],"cwd":["/workspace"],"timeout_sec":15}}
        """,
        """
        {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-shape","argv":["/bin/echo"],"cwd":"/workspace","env":{"OK":1},"timeout_sec":15}}
        """,
        """
        {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-shape","argv":["/bin/echo"],"cwd":"/workspace","timeout_sec":"15"}}
        """,
    ]

    for request in malformedRequests {
        let responseData = try server.handleRequestData(request.data(using: .utf8)!)
        let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]
        #expect(json?["error_code"] as? String == "invalid_request")
    }
}

@Test func unixSocketServerRejectsInvalidExecGuestContract() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: RecordingGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-exec-contract","template":"/tmp/template.img","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    _ = try server.handleRequestData(createRequest)

    let invalidRequestsAndCodes = [
        (
            """
            {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-contract","argv":[],"cwd":"/workspace","timeout_sec":15}}
            """,
            "exec_argv_invalid"
        ),
        (
            """
            {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-contract","argv":["/bin/echo"],"cwd":"/workspace/../tmp","timeout_sec":15}}
            """,
            "exec_cwd_invalid"
        ),
        (
            """
            {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-contract","argv":["/bin/echo"],"cwd":"/workspace","env":{"BAD=KEY":"1"},"timeout_sec":15}}
            """,
            "exec_env_invalid"
        ),
        (
            """
            {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-contract","argv":["/bin/echo"],"cwd":"/workspace","timeout_sec":0}}
            """,
            "exec_timeout_invalid"
        ),
    ]

    for (request, expectedCode) in invalidRequestsAndCodes {
        let responseData = try server.handleRequestData(request.data(using: .utf8)!)
        let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]
        #expect(json?["error_code"] as? String == expectedCode)
    }
}

@Test func unixSocketServerExecGuestAcceptsMaxOutputBytes() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: StaticOutputGuestBridge(stdout: String(repeating: "o", count: 100), stderr: String(repeating: "e", count: 100))
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-exec-output-route","template":"/tmp/template.img","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    _ = try server.handleRequestData(createRequest)

    let execRequest = """
    {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-output-route","argv":["/bin/echo","ok"],"cwd":"/workspace","timeout_sec":15,"max_output_bytes":10}}
    """.data(using: .utf8)!
    let responseData = try server.handleRequestData(execRequest)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]
    let details = json?["details"] as? [String: Any]

    let stdout = json?["stdout"] as? String ?? ""
    let stderr = json?["stderr"] as? String ?? ""
    #expect(Data(stdout.utf8).count + Data(stderr.utf8).count <= 10)
    #expect(stdout.isEmpty == false)
    #expect(stderr.isEmpty == false)
    #expect(details?["output_limit_bytes"] as? String == "10")
    #expect(details?["stdout_truncated"] as? String == "true")
    #expect(details?["stderr_truncated"] as? String == "true")
}

@Test func unixSocketServerRejectsMalformedExecGuestMaxOutputBytes() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: RecordingGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-exec-output-shape","template":"/tmp/template.img","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    _ = try server.handleRequestData(createRequest)

    let execRequest = """
    {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-output-shape","argv":["/bin/echo","ok"],"cwd":"/workspace","timeout_sec":15,"max_output_bytes":"10"}}
    """.data(using: .utf8)!
    let responseData = try server.handleRequestData(execRequest)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["error_code"] as? String == "invalid_request")
}

@Test func unixSocketServerRejectsInvalidExecGuestMaxOutputBytes() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: RecordingGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-exec-output-invalid","template":"/tmp/template.img","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    _ = try server.handleRequestData(createRequest)

    let execRequest = """
    {"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"vm-exec-output-invalid","argv":["/bin/echo","ok"],"cwd":"/workspace","timeout_sec":15,"max_output_bytes":0}}
    """.data(using: .utf8)!
    let responseData = try server.handleRequestData(execRequest)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["error_code"] as? String == "exec_output_limit_invalid")
    #expect(json?["message"] as? String == "output_limit_out_of_range")
}

@Test func unixSocketServerForwardsCreateVMOwnershipMetadata() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: ReadyGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-owned","owner":"tldw","runtime":"vz_linux","run_id":"run-owned","session_id":"session-owned","session_mode":true,"template_id":"vz_linux:template-owned","template":"/tmp/template.img","run_manifest_path":"/tmp/image-store/runs/run-owned/manifest.json","planning_source":"image_store","workspace_path":"/workspace"}}
    """.data(using: .utf8)!
    let createResponseData = try server.handleRequestData(createRequest)
    let createJSON = try JSONSerialization.jsonObject(with: createResponseData) as? [String: Any]
    let metadata = createJSON?["metadata"] as? [String: Any]

    #expect(createJSON?["vm_id"] as? String == "vm-owned")
    #expect(metadata?["owner"] as? String == "tldw")
    #expect(metadata?["runtime"] as? String == "vz_linux")
    #expect(metadata?["run_id"] as? String == "run-owned")
    #expect(metadata?["session_id"] as? String == "session-owned")
    #expect(metadata?["session_mode"] as? Bool == true)
    #expect(metadata?["template_id"] as? String == "vz_linux:template-owned")
    #expect(metadata?["template_path"] as? String == "/tmp/template.img")
    #expect(metadata?["run_manifest_path"] as? String == "/tmp/image-store/runs/run-owned/manifest.json")
    #expect(metadata?["planning_source"] as? String == "image_store")
    #expect(metadata?["workspace_path"] as? String == "/workspace")
    #expect(metadata?["network_policy"] as? String == "deny_all")
    #expect((metadata?["created_at"] as? String)?.isEmpty == false)
}

@Test func unixSocketServerRejectsCreateVMUnsupportedNetworkPolicy() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: ReadyGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-allowlist","template":"/tmp/template.img","workspace_path":"/workspace","network_policy":"allowlist"}}
    """.data(using: .utf8)!
    let responseData = try server.handleRequestData(createRequest)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["error_code"] as? String == "strict_allowlist_not_supported")
    #expect(json?["message"] as? String == "allowlist")
    #expect(registry.status(vmID: "vm-allowlist") == nil)
}

@Test func unixSocketServerRejectsCreateVMNonStringNetworkPolicy() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: ReadyGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let createRequest = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-malformed-policy","template":"/tmp/template.img","workspace_path":"/workspace","network_policy":["deny_all"]}}
    """.data(using: .utf8)!
    let responseData = try server.handleRequestData(createRequest)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["error_code"] as? String == "invalid_request")
    #expect(registry.status(vmID: "vm-malformed-policy") == nil)
}

@Test func unixSocketServerRejectsInvalidCreateVMContractBeforeBoot() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: ReadyGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )

    let cases = [
        (
            """
            {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-runtime","runtime":"vz_macos","template":"/tmp/template.img","workspace_path":"/workspace"}}
            """,
            "runtime_unsupported",
            "vz_macos",
            "vm-runtime"
        ),
        (
            """
            {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"bad/name","template":"/tmp/template.img","workspace_path":"/workspace"}}
            """,
            "create_vm_request_invalid",
            "vm_id_invalid",
            "bad/name"
        ),
        (
            """
            {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-template","template":"relative.img","workspace_path":"/workspace"}}
            """,
            "create_vm_request_invalid",
            "template_path_invalid",
            "vm-template"
        ),
        (
            """
            {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-workspace","template":"/tmp/template.img","workspace_path":"workspace"}}
            """,
            "create_vm_request_invalid",
            "workspace_path_invalid",
            "vm-workspace"
        ),
        (
            """
            {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-timeout","template":"/tmp/template.img","workspace_path":"/workspace","timeout_sec":0}}
            """,
            "create_vm_timeout_invalid",
            "timeout_out_of_range",
            "vm-timeout"
        ),
        (
            """
            {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-timeout-shape","template":"/tmp/template.img","workspace_path":"/workspace","timeout_sec":"30"}}
            """,
            "invalid_request",
            "invalid_request",
            "vm-timeout-shape"
        ),
    ]

    for (request, expectedCode, expectedMessage, vmID) in cases {
        let responseData = try server.handleRequestData(request.data(using: .utf8)!)
        let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]
        #expect(json?["error_code"] as? String == expectedCode)
        #expect(json?["message"] as? String == expectedMessage)
        #expect(registry.status(vmID: vmID) == nil)
    }
}

@Test func unixSocketServerRejectsSymlinkParentCreateVMPathBeforeBoot() throws {
    let root = URL(fileURLWithPath: NSTemporaryDirectory())
        .appendingPathComponent("macos-vz-create-vm-\(UUID().uuidString)")
    let target = root.appendingPathComponent("target", isDirectory: true)
    let link = root.appendingPathComponent("workspace-link", isDirectory: true)
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: target.path)
    defer { try? FileManager.default.removeItem(at: root) }

    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: ReadyGuestBridge()
    )
    let service = HelperService(
        hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true),
        registry: registry,
        vmManager: manager
    )
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: service
    )
    let workspacePath = link.appendingPathComponent("nested-workspace").path
    let request = """
    {"operation":"create_vm","protocol_version":"1","request":{"vm_name":"vm-symlink-parent","template":"/tmp/template.img","workspace_path":"\(workspacePath)"}}
    """

    let responseData = try server.handleRequestData(request.data(using: .utf8)!)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["error_code"] as? String == "create_vm_request_invalid")
    #expect(json?["message"] as? String == "workspace_path_invalid")
    #expect(registry.status(vmID: "vm-symlink-parent") == nil)
}

@Test func unixSocketServerRejectsValidateHostNonStringNetworkPolicy() throws {
    let server = UnixSocketServer(
        socketPath: "/tmp/macos-vz-helper.sock",
        service: HelperService(hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true))
    )

    let validateRequest = """
    {"operation":"validate_host","protocol_version":"1","request":{"runtime":"vz_linux","network_policy":{"mode":"deny_all"}}}
    """.data(using: .utf8)!
    let responseData = try server.handleRequestData(validateRequest)
    let json = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(json?["error_code"] as? String == "invalid_request")
}

private final class BlockingGuest: GuestBridging {
    let entered = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)

    private func block(_ vmID: String) throws {
        if vmID == "A" {
            entered.signal()
            guard release.wait(timeout: .now() + 8) == .success else {
                throw TestFailure.socketReadFailed
            }
        }
    }

    func waitUntilReady(vmID: String, timeoutSeconds: TimeInterval) throws {
        try block(vmID)
    }

    func guestInfo(vmID: String) -> GuestAgentInfo? { nil }

    func exec(
        vmID: String, argv: [String], cwd: String, env: [String: String],
        timeoutSeconds: TimeInterval, maxOutputBytes: Int?
    ) throws -> GuestExecResult {
        try block(vmID)
        let output = vmID == "large" ? String(repeating: "x", count: 4 * 1024 * 1024) : vmID
        return GuestExecResult(exitCode: 0, stdout: output, stderr: "", details: [:])
    }
}

private func runForTest(_ server: UnixSocketServer) throws -> () -> Void {
    try server.start()
    let stopped = DispatchSemaphore(value: 0)
    DispatchQueue.global().async {
        defer { stopped.signal() }
        do {
            try server.run()
        } catch {
            Issue.record(error)
        }
    }
    return {
        server.stop()
        #expect(stopped.wait(timeout: .now() + 2) == .success)
    }
}

private func callHelper(_ path: String, _ operation: String, _ request: String = "{}") throws -> [String: Any] {
    let data = try sendSocketRequest(
        socketPath: path,
        payload: """
            {"operation":"\(operation)","protocol_version":"1","request":\(request)}
            """ + "\n"
    )
    return try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
}

@Test(arguments: ["create_vm", "exec_guest"])
func unixSocketServerIsolatesBusyVM(operation: String) throws {
    let directory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let path = directory.appendingPathComponent("helper.sock").path
    let registry = VMRegistry()
    let guest = BlockingGuest()
    let manager = VZLinuxVMManager(registry: registry, bootDriver: RecordingBootDriver(), guestBridge: guest)
    let service = HelperService(registry: registry, vmManager: manager)
    let server = UnixSocketServer(socketPath: path, service: service)
    let create = #"{"vm_name":"A","template":"/tmp/template.img","workspace_path":"/workspace"}"#
    let exec = #"{"vm_id":"A","argv":["echo"]}"#
    if operation == "exec_guest" {
        registry.upsert(vmID: "A", state: "running", healthy: true)
    }
    registry.upsert(vmID: "B", state: "running", healthy: true)
    let stop = try runForTest(server)
    defer { stop() }
    let done = DispatchGroup()
    done.enter()
    DispatchQueue.global().async {
        defer { done.leave() }
        do {
            let response = try callHelper(path, operation, operation == "create_vm" ? create : exec)
            #expect(response["error_code"] == nil)
        } catch { Issue.record(error) }
    }
    var pingFD: Int32?
    defer {
        guest.release.signal()
        #expect(done.wait(timeout: .now() + 2) == .success)
        if let pingFD { close(pingFD) }
    }
    try #require(guest.entered.wait(timeout: .now() + 2) == .success)
    let pending = try connectForTest(path)
    pingFD = pending
    try writeForTest(pending, #"{"operation":"ping","protocol_version":"1","request":{}}"# + "\n")
    var readable = pollfd(fd: pending, events: Int16(POLLIN), revents: 0)
    try #require(Darwin.poll(&readable, 1, 750) == 1, "Ping must return before releasing guest A")
    let pingData = try readForTest(pending)
    let ping = try #require(JSONSerialization.jsonObject(with: pingData) as? [String: Any])
    #expect(ping["status"] as? String == "ok")
    let listing = try callHelper(path, "list_vms")
    #expect((listing["vms"] as? [[String: Any]])?.count == 2)
    let status = try callHelper(path, "get_vm_status", #"{"vm_id":"A"}"#)
    #expect(status["state"] as? String == (operation == "create_vm" ? "booting" : "running"))
    let other = try callHelper(path, "exec_guest", #"{"vm_id":"B","argv":["echo"]}"#)
    #expect(other["stdout"] as? String == "B")
    let terminated = try callHelper(path, "terminate_vm", #"{"vm_id":"B"}"#)
    #expect(terminated["terminated"] as? Bool == true)
    for (op, request) in [("create_vm", create), ("exec_guest", exec), ("terminate_vm", #"{"vm_id":"A"}"#)] {
        let conflict = try callHelper(path, op, request)
        #expect(conflict["error_code"] as? String == "guest_request_in_flight")
    }
    guest.release.signal()
    try #require(done.wait(timeout: .now() + 2) == .success)
    let retry = try callHelper(path, "terminate_vm", #"{"vm_id":"A"}"#)
    #expect(retry["terminated"] as? Bool == true)
}

@Test func unixSocketServerReleasesIdleAndBlockedClients() throws {
    let directory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let path = directory.appendingPathComponent("helper.sock").path
    let registry = VMRegistry()
    registry.upsert(vmID: "large", state: "running", healthy: true)
    let manager = VZLinuxVMManager(registry: registry, guestBridge: BlockingGuest())
    let server = UnixSocketServer(
        socketPath: path, service: HelperService(registry: registry, vmManager: manager),
        maxConnections: 1, frameTimeout: 0.4
    )
    let stop = try runForTest(server)
    defer { stop() }

    let idle = try connectForTest(path)
    defer { close(idle) }
    let waiting = try connectForTest(path)
    defer { close(waiting) }
    try writeForTest(waiting, #"{"operation":"ping","protocol_version":"1","request":{}}"# + "\n")
    var readable = pollfd(fd: waiting, events: Int16(POLLIN), revents: 0)
    #expect(Darwin.poll(&readable, 1, 50) == 0)
    var byte: UInt8 = 0
    #expect(recv(idle, &byte, 1, 0) == 0)
    #expect(recv(waiting, &byte, 1, 0) == 1)

    let stalled = try connectForTest(path)
    defer { close(stalled) }
    let request = #"{"operation":"exec_guest","protocol_version":"1","request":{"vm_id":"large","argv":["echo"]}}"#
    try writeForTest(stalled, request + "\n")
    #expect(recv(stalled, &byte, 1, MSG_PEEK) == 1)
    let ping = try callHelper(path, "ping")
    #expect(ping["status"] as? String == "ok")
}

@Test func unixSocketServerServesPingOverRealSocket() throws {
    let socketDirectory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: socketDirectory) }
    let socketPath = socketDirectory.appendingPathComponent("helper.sock").path
    let server = UnixSocketServer(
        socketPath: socketPath,
        service: HelperService()
    )

    let queue = DispatchQueue(label: "macos-vz-helper-test-server")
    queue.async {
        try? server.run()
    }
    defer {
        server.stop()
    }

    try waitForSocket(at: socketPath)

    let responseData = try sendSocketRequest(
        socketPath: socketPath,
        payload: """
        {"operation":"ping","protocol_version":"1","request":{}}
        """ + "\n"
    )
    let responseJSON = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]

    #expect(responseJSON?["protocol_version"] as? String == "1")
    #expect(responseJSON?["helper_version"] as? String == "0.1.0")
    #expect(responseJSON?["status"] as? String == "ok")
}

@Test func unixSocketServerSurvivesActiveListenerProbe() throws {
    let directory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let path = directory.appendingPathComponent("helper.sock").path
    let server = UnixSocketServer(socketPath: path, service: HelperService(helperInstanceID: "original"))
    try server.start()
    defer { server.stop() }

    let challenger = UnixSocketServer(socketPath: path, service: HelperService())
    do {
        try challenger.start()
        Issue.record("A second helper replaced the active listener")
        return
    } catch UnixSocketServerError.existingSocketPathIsActive(let existing) {
        #expect(existing == path)
    }

    // Queue a ping behind the empty probe. Drain all pending clients on
    // this thread so shutdown cannot race another thread blocked in accept.
    let ping = #"{"operation":"ping","protocol_version":"1","request":{}}"# + "\n"
    let data = try sendSocketRequest(socketPath: path, payload: ping) {
        var io = UnixSocketServer.SocketIO()
        io.ready = { fd in
            var listener = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            if Darwin.poll(&listener, 1, 0) == 0 {
                server.stop()
                return 0
            }
            return 1
        }
        try server.run(io: io)
    }
    let response = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    #expect((response["details"] as? [String: String])?["helper_instance_id"] == "original")
}

@Test func unixSocketServerIsolatesDisconnectedClients() throws {
    let directory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let registry = VMRegistry()
    registry.upsert(vmID: "existing", state: "running", healthy: true)
    let server = UnixSocketServer(
        socketPath: directory.appendingPathComponent("helper.sock").path,
        service: HelperService(registry: registry, helperInstanceID: "persistent"),
        maxConnections: 1
    )
    defer { server.stop() }

    // Script transport errors while using real descriptors for ownership,
    // SO_NOSIGPIPE and short writes. Reach EOF on every peer after service.
    enum Client: CaseIterable { case probe, reset, brokenPipe, stalledWrite, invalid, ping, status }
    var pending: [Int32] = []
    var peers: [Client: Int32] = [:]
    defer {
        for fd in pending { close(fd) }
        for fd in peers.values { close(fd) }
    }
    for client in Client.allCases {
        var pair: [Int32] = [-1, -1]
        try #require(socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0)
        pending.append(pair[0])
        peers[client] = pair[1]
        setSocketReceiveTimeoutForTest(pair[1])
        let payload: String
        switch client {
        case .probe, .reset: payload = ""
        case .invalid: payload = "{bad json}\n"
        case .status:
            payload = #"{"operation":"get_vm_status","protocol_version":"1","request":{"vm_id":"existing"}}"# + "\n"
        default: payload = #"{"operation":"ping","protocol_version":"1","request":{}}"# + "\n"
        }
        if !payload.isEmpty {
            let written = Data(payload.utf8).withUnsafeBytes { Darwin.write(pair[1], $0.baseAddress, $0.count) }
            try #require(written == payload.utf8.count)
        }
        try #require(shutdown(pair[1], SHUT_WR) == 0)
    }

    var io = UnixSocketServer.SocketIO()
    io.ready = { _ in 1 }
    var interruptions: [Int32] = [EINTR, ECONNABORTED]
    var current = Client.probe
    io.accept = { _ in
        if !interruptions.isEmpty {
            errno = interruptions.removeFirst()
            return -1
        }
        guard !pending.isEmpty else {
            errno = EMFILE
            return -1
        }
        current = Client.allCases[Client.allCases.count - pending.count]
        return pending.removeFirst()
    }
    var interruptRead = true
    io.read = { fd, buffer in
        if current == .reset {
            errno = ECONNRESET
            return -1
        }
        if current == .ping && interruptRead {
            interruptRead = false
            errno = EINTR
            return -1
        }
        return Darwin.recv(fd, buffer.baseAddress, buffer.count, 0)
    }
    var interruptedZeroProgress = false
    var interruptWrite = true
    io.write = { fd, buffer in
        if current == .brokenPipe {
            var enabled: Int32 = 0
            var length = socklen_t(MemoryLayout<Int32>.size)
            #expect(getsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, &length) == 0)
            #expect(enabled == 1)
            errno = EPIPE
            return -1
        }
        if current == .stalledWrite {
            if interruptedZeroProgress {
                Issue.record("Retried a zero-length write")
                errno = EPIPE
                return -1
            }
            interruptedZeroProgress = true
            return 0
        }
        if current == .ping && interruptWrite {
            interruptWrite = false
            errno = EINTR
            return -1
        }
        return Darwin.write(fd, buffer.baseAddress, min(40, buffer.count))
    }
    do {
        try server.run(io: io)
        Issue.record("A fatal listener failure should reach the daemon")
    } catch UnixSocketServerError.acceptFailed(let code) {
        #expect(code == EMFILE)
    }
    #expect(pending.isEmpty)
    #expect(interruptedZeroProgress)
    for (client, fd) in peers {
        var data = Data()
        var bytes = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = recv(fd, &bytes, bytes.count, 0)
            try #require(count >= 0, "Client socket did not reach EOF")
            if count == 0 { break }
            data.append(bytes, count: count)
        }
        switch client {
        case .probe, .reset, .brokenPipe, .stalledWrite:
            #expect(data.isEmpty)
        case .invalid:
            let error = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(error["error_code"] as? String == "invalid_request")
        case .ping, .status:
            let response = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect((response["details"] as? [String: String])?["helper_instance_id"] == "persistent")
            if client == .ping {
                #expect(response["status"] as? String == "ok")
            } else {
                #expect(response["vm_id"] as? String == "existing")
                #expect(response["state"] as? String == "running")
            }
        }
    }
}

@Test func unixSocketServerRefusesExistingRegularFileSocketPath() throws {
    let dir = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let socket = dir.appendingPathComponent("helper.sock")
    try "do not remove".write(to: socket, atomically: true, encoding: .utf8)
    let server = UnixSocketServer(socketPath: socket.path, service: HelperService())
    defer { server.stop() }

    #expect(throws: UnixSocketServerError.self) {
        try server.start()
    }
    #expect(FileManager.default.fileExists(atPath: socket.path))
}

@Test func unixSocketServerRefusesSymlinkSocketPath() throws {
    let dir = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let target = dir.appendingPathComponent("target")
    let socket = dir.appendingPathComponent("helper.sock")
    try "target".write(to: target, atomically: true, encoding: .utf8)
    try FileManager.default.createSymbolicLink(atPath: socket.path, withDestinationPath: target.path)

    let server = UnixSocketServer(socketPath: socket.path, service: HelperService())
    defer { server.stop() }

    #expect(throws: UnixSocketServerError.self) {
        try server.start()
    }
    #expect(FileManager.default.fileExists(atPath: socket.path))
}

@Test func unixSocketServerRemovesExistingSocketPath() throws {
    let socketDirectory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: socketDirectory) }
    let socketPath = socketDirectory.appendingPathComponent("helper.sock").path
    let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { return }
    defer {
        close(fd)
    }

    try bindSocketForTest(fd: fd, path: socketPath)
    let server = UnixSocketServer(socketPath: socketPath, service: HelperService())
    try server.start()
    defer { server.stop() }

    #expect(FileManager.default.fileExists(atPath: socketPath))
}

@Test func unixSocketServerRefusesActiveSocketPath() throws {
    let socketDirectory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: socketDirectory) }
    let socketPath = socketDirectory.appendingPathComponent("helper.sock").path
    let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { return }
    defer {
        close(fd)
    }

    try bindSocketForTest(fd: fd, path: socketPath)
    guard Darwin.listen(fd, SOMAXCONN) == 0 else {
        throw TestFailure.socketListenFailed
    }

    do {
        let server = UnixSocketServer(socketPath: socketPath, service: HelperService())
        #expect(throws: UnixSocketServerError.self) {
            try server.start()
        }
    }

    let acceptedFD = try acceptConnectionForTest(fd: fd)
    defer { close(acceptedFD) }
    setSocketReceiveTimeoutForTest(acceptedFD)
    var buffer = [UInt8](repeating: 0, count: 512)
    let readCount = recv(acceptedFD, &buffer, buffer.count, 0)
    #expect(readCount <= 0)

    let clientFD = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
    guard clientFD >= 0 else { return }
    defer { close(clientFD) }

    let address = try unixSocketAddress(path: socketPath)
    let connectResult = withUnsafePointer(to: address.value) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
            connect(clientFD, sockaddrPointer, address.length)
        }
    }
    #expect(connectResult == 0)
}

@Test func unixSocketServerDoesNotRemoveReplacementPathOnStop() throws {
    let socketDirectory = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: socketDirectory) }
    let socketPath = socketDirectory.appendingPathComponent("helper.sock").path
    let replacementURL = URL(fileURLWithPath: socketPath)
    let server = UnixSocketServer(socketPath: socketPath, service: HelperService())
    try server.start()
    defer {
        server.stop()
    }

    unlink(socketPath)
    try "replacement".write(to: replacementURL, atomically: true, encoding: .utf8)

    server.stop()

    #expect(FileManager.default.fileExists(atPath: socketPath))
    #expect(try String(contentsOf: replacementURL, encoding: .utf8) == "replacement")
}

@Test func unixSocketServerCreatesMissingSocketParentAsOwnerOnly() throws {
    let root = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let runtimeDirectory = root.appendingPathComponent("runtime")
    let socketPath = runtimeDirectory.appendingPathComponent("helper.sock").path
    let server = UnixSocketServer(socketPath: socketPath, service: HelperService())

    try server.start()
    defer { server.stop() }

    let permissions = try socketParentPermissions(at: runtimeDirectory)
    #expect(permissions == 0o700)
}

@Test func unixSocketServerRefusesGroupAccessibleSocketParent() throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory())
        .appendingPathComponent("macos-vz-helper-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    chmod(dir.path, 0o755)
    defer { try? FileManager.default.removeItem(at: dir) }

    let socket = dir.appendingPathComponent("helper.sock")
    let server = UnixSocketServer(socketPath: socket.path, service: HelperService())
    defer { server.stop() }

    #expect(throws: UnixSocketServerError.self) {
        try server.start()
    }
    #expect(!FileManager.default.fileExists(atPath: socket.path))
}

@Test func unixSocketServerRefusesMissingSocketParentUnderGroupAccessibleParent() throws {
    let root = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let sharedParent = root.appendingPathComponent("shared")
    try FileManager.default.createDirectory(at: sharedParent, withIntermediateDirectories: true)
    chmod(sharedParent.path, 0o755)

    let runtimeDirectory = sharedParent.appendingPathComponent("runtime")
    let socket = runtimeDirectory.appendingPathComponent("helper.sock")
    let server = UnixSocketServer(socketPath: socket.path, service: HelperService())
    defer { server.stop() }

    #expect(throws: UnixSocketServerError.self) {
        try server.start()
    }
    #expect(!FileManager.default.fileExists(atPath: runtimeDirectory.path))
}

@Test func unixSocketServerRefusesMissingSocketParentThroughSymlinkAncestor() throws {
    let root = try makePrivateTemporaryDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let target = root.appendingPathComponent("target")
    let link = root.appendingPathComponent("link")
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
    chmod(target.path, 0o700)
    try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: target.path)

    let runtimeDirectory = link.appendingPathComponent("runtime")
    let socket = runtimeDirectory.appendingPathComponent("helper.sock")
    let server = UnixSocketServer(socketPath: socket.path, service: HelperService())
    defer { server.stop() }

    #expect(throws: UnixSocketServerError.self) {
        try server.start()
    }
    #expect(!FileManager.default.fileExists(atPath: target.appendingPathComponent("runtime").path))
}

private func makePrivateTemporaryDirectory() throws -> URL {
    let directory = URL(fileURLWithPath: "/tmp")
        .appendingPathComponent("macos-vz-helper-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
        at: directory,
        withIntermediateDirectories: true,
        attributes: [.posixPermissions: 0o700]
    )
    chmod(directory.path, 0o700)
    return directory
}

private func socketParentPermissions(at url: URL) throws -> Int {
    let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
    let permissions = attributes[.posixPermissions] as? NSNumber
    return permissions?.intValue ?? -1
}

private func acceptConnectionForTest(fd: Int32) throws -> Int32 {
    let acceptedFD = Darwin.accept(fd, nil, nil)
    guard acceptedFD >= 0 else {
        throw TestFailure.socketAcceptFailed
    }
    return acceptedFD
}

private func setSocketReceiveTimeoutForTest(_ fd: Int32) {
    var timeout = timeval(tv_sec: 0, tv_usec: 200_000)
    withUnsafePointer(to: &timeout) { pointer in
        pointer.withMemoryRebound(to: UInt8.self, capacity: MemoryLayout<timeval>.size) { rawPointer in
            _ = setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, rawPointer, socklen_t(MemoryLayout<timeval>.size))
        }
    }
}

private func waitForSocket(at path: String, timeoutSeconds: TimeInterval = 2.0) throws {
    let deadline = Date().addingTimeInterval(timeoutSeconds)
    while Date() < deadline {
        if FileManager.default.fileExists(atPath: path) {
            return
        }
        Thread.sleep(forTimeInterval: 0.05)
    }
    throw TestFailure.socketNotReady
}

private func bindSocketForTest(fd: Int32, path: String) throws {
    let address = try unixSocketAddress(path: path)
    let bindResult = withUnsafePointer(to: address.value) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
            Darwin.bind(fd, sockaddrPointer, address.length)
        }
    }
    guard bindResult == 0 else {
        throw TestFailure.socketBindFailed
    }
}

private func connectForTest(_ socketPath: String) throws -> Int32 {
    let clientFD = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
    guard clientFD >= 0 else {
        throw TestFailure.clientSocketUnavailable
    }
    var connected = false
    defer { if !connected { close(clientFD) } }
    let address = try unixSocketAddress(path: socketPath)
    let connectResult = withUnsafePointer(to: address.value) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
            connect(clientFD, sockaddrPointer, address.length)
        }
    }
    guard connectResult == 0 else {
        throw TestFailure.socketConnectFailed
    }

    var timeout = timeval(tv_sec: 2, tv_usec: 0)
    guard setsockopt(clientFD, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size)) == 0 else {
        throw TestFailure.socketReadFailed
    }
    connected = true
    return clientFD
}

private func writeForTest(_ clientFD: Int32, _ payload: String) throws {
    let payloadData = Data(payload.utf8)
    try payloadData.withUnsafeBytes { rawBuffer in
        guard let baseAddress = rawBuffer.baseAddress else {
            return
        }
        if Darwin.write(clientFD, baseAddress, rawBuffer.count) != rawBuffer.count {
            throw TestFailure.socketWriteFailed
        }
    }
}

private func sendSocketRequest(socketPath: String, payload: String, beforeRead: () throws -> Void = {}) throws -> Data {
    let clientFD = try connectForTest(socketPath)
    defer { close(clientFD) }
    try writeForTest(clientFD, payload)
    try beforeRead()
    return try readForTest(clientFD)
}

private func readForTest(_ clientFD: Int32) throws -> Data {
    var data = Data()
    var buffer = [UInt8](repeating: 0, count: 4096)
    while data.last != 0x0A {
        let readCount = recv(clientFD, &buffer, buffer.count, 0)
        guard readCount > 0 else {
            throw TestFailure.socketReadFailed
        }
        data.append(buffer, count: readCount)
    }
    return data.trimmingTrailingNewlines()
}

private func unixSocketAddress(path: String) throws -> (value: sockaddr_un, length: socklen_t) {
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    let pathBytes = Array(path.utf8CString)
    let maxLength = MemoryLayout.size(ofValue: address.sun_path)
    if pathBytes.count > maxLength {
        throw TestFailure.socketPathTooLong
    }
    withUnsafeMutablePointer(to: &address.sun_path.0) { pointer in
        pointer.initialize(repeating: 0, count: maxLength)
        for (index, byte) in pathBytes.enumerated() {
            pointer.advanced(by: index).pointee = byte
        }
    }
    return (address, socklen_t(MemoryLayout<sa_family_t>.size + pathBytes.count))
}

private enum TestFailure: Error {
    case socketAcceptFailed
    case socketBindFailed
    case clientSocketUnavailable
    case socketConnectFailed
    case socketListenFailed
    case socketNotReady
    case socketPathTooLong
    case socketReadFailed
    case socketWriteFailed
}

private extension Data {
    func trimmingTrailingNewlines() -> Data {
        var trimmed = self
        while let last = trimmed.last, last == 0x0A || last == 0x0D {
            trimmed.removeLast()
        }
        return trimmed
    }
}
