import Foundation
import Testing

@testable import MacOSVZHelperDaemon

/// Deliver callbacks in a chosen order, even after the channel has been replaced.
private final class HandoffChannel: VSockChanneling {
    private var receive: ((Result<Data, Error>) -> Void)?
    var onWrite: (() throws -> Void)?
    private(set) var writes = 0

    func startReading(_ handler: @escaping (Result<Data, Error>) -> Void) {
        receive = handler
    }

    func writeLine(_ data: Data) throws {
        writes += 1
        try onWrite?()
    }

    func close() {}

    func disconnect() {
        receive?(.failure(VSockSessionError.closed))
    }

    func deliver(_ data: Data) {
        receive?(.success(data))
    }

    func initialize(_ type: String = "handshake", token: String = "fixture") {
        deliver(
            Data(
                #"{"protocol_version":"1","request_id":"init","type":"\#(type)","vm_id":"vm","connection_token":"\#(token)","guest_version":"1"}"#
                    .utf8))
    }

    func ready() {
        deliver(Data(#"{"protocol_version":"1","request_id":"ready","type":"ready"}"#.utf8))
    }
}

private let request = Data(#"{"request_id":"op","type":"exec"}"#.utf8)
private let response = Data(#"{"request_id":"op","exit_code":0}"#.utf8)

private func attach(_ channel: HandoffChannel) -> VSockSession {
    let session = VSockSession(vmID: "vm", connectionToken: "fixture", workspaceRoot: "/workspace", port: 1024)
    session.attach(channel: channel)
    return session
}

@Test(arguments: ["handshake", "reconnect"])
func handoffAcceptsBothGuestInitializationPaths(type: String) throws {
    let channel = HandoffChannel()
    let session = attach(channel)
    channel.initialize(type)
    channel.ready()
    try session.waitUntilReady(timeoutSeconds: 0.1)
    #expect(channel.writes == 2)
}

@Test(arguments: ["missing", "handshake", "reconnect"])
func handoffCannotPublishReadyWithoutAcceptedInitialization(type: String) {
    let channel = HandoffChannel()
    let session = attach(channel)
    if type != "missing" {
        channel.initialize(type, token: "wrong")
    }
    channel.ready()
    #expect(throws: VSockSessionError.self) { try session.waitUntilReady(timeoutSeconds: 0.01) }
    #expect(channel.writes == 0)
}

@Test func handoffDoesNotTransferHandshakeOrGuestInfo() {
    let old = HandoffChannel()
    let session = attach(old)
    old.initialize()
    #expect(session.currentGuestInfo() != nil)
    let current = HandoffChannel()
    session.attach(channel: current)
    old.ready()
    #expect(session.currentGuestInfo() == nil)
    current.ready()
    #expect(throws: VSockSessionError.self) { try session.waitUntilReady(timeoutSeconds: 0.01) }
    #expect(current.writes == 0)
}

@Test func handoffIgnoresOldCallbacksDuringCurrentRequest() throws {
    let old = HandoffChannel()
    let session = attach(old)
    old.initialize()
    old.ready()
    let current = HandoffChannel()
    session.attach(channel: current)
    current.initialize("reconnect")
    current.ready()
    current.onWrite = { [weak current] in
        old.deliver(Data(#"{"request_id":"op","exit_code":1}"#.utf8))
        old.disconnect()
        current?.deliver(response)
    }
    let result = try session.sendExecRequest(request, timeoutSeconds: 0.1)
    #expect(result == response)
    try session.waitUntilReady(timeoutSeconds: 0.1)
}

@Test func handoffResolvesReplacedRequestBeforeNewWrite() throws {
    let old = HandoffChannel()
    let session = attach(old)
    old.initialize()
    old.ready()
    var replacementResult: Data?
    old.onWrite = { [weak session] in
        let current = HandoffChannel()
        session?.attach(channel: current)
        current.initialize("reconnect")
        current.ready()
        current.onWrite = { [weak current] in current?.deliver(response) }
        replacementResult = try session?.sendExecRequest(request, timeoutSeconds: 0.1)
    }
    do {
        _ = try session.sendExecRequest(request, timeoutSeconds: 0.1)
        Issue.record("A replaced request must fail")
    } catch VSockSessionError.closed {}
    #expect(replacementResult == response)
}

@Test func handoffWriteFailureReleasesRequestSlot() throws {
    let channel = HandoffChannel()
    let session = attach(channel)
    channel.initialize()
    channel.ready()
    channel.onWrite = { throw VSockSessionError.closed }
    #expect(throws: VSockSessionError.self) { try session.sendExecRequest(request, timeoutSeconds: 0.1) }
    channel.onWrite = { [weak channel] in channel?.deliver(response) }
    let result = try session.sendExecRequest(request, timeoutSeconds: 0.1)
    #expect(result == response)
}

@Test func handoffDoesNotLoseDeliveredResultOnImmediateClose() throws {
    let channel = HandoffChannel()
    let session = attach(channel)
    channel.initialize()
    channel.ready()
    channel.onWrite = { [weak channel] in
        channel?.deliver(response)
        channel?.disconnect()
    }
    let result = try session.sendExecRequest(request, timeoutSeconds: 0.1)
    #expect(result == response)
}

@Test(arguments: ["handshake", "ready"])
func handoffSkipsOldPublicationWhenChannelChangesDuringAcknowledgement(type: String) throws {
    let old = HandoffChannel()
    let session = attach(old)
    let current = HandoffChannel()
    if type == "ready" {
        old.initialize()
    }
    old.onWrite = { [weak session] in session?.attach(channel: current) }
    if type == "handshake" {
        old.initialize()
    } else {
        old.ready()
    }

    #expect(session.currentGuestInfo() == nil)
    #expect(throws: VSockSessionError.self) { try session.waitUntilReady(timeoutSeconds: 0.001) }
    #expect(current.writes == 0)
    current.initialize("reconnect")
    current.ready()
    try session.waitUntilReady(timeoutSeconds: 0.1)
}

@Test func handoffRetainsAnActiveRequestWhenASecondCallerIsRejected() throws {
    let channel = HandoffChannel()
    let session = attach(channel)
    channel.initialize()
    channel.ready()
    channel.onWrite = { [weak channel, weak session] in
        channel?.onWrite = nil
        do {
            _ = try session?.sendExecRequest(request, timeoutSeconds: 0.1)
            Issue.record("A second caller must wait for the request slot")
        } catch VSockSessionError.requestAlreadyInFlight {}
        channel?.deliver(response)
    }
    let result = try session.sendExecRequest(request, timeoutSeconds: 0.1)
    #expect(result == response)
}
