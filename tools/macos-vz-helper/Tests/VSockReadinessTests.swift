import Foundation
import Testing
@testable import MacOSVZHelperDaemon

// Run the competing transition at the first possible point after a critical
// section, without sleeps or assumptions about the order of scheduled threads.
private final class ReadinessLock: NSLock, @unchecked Sendable {
    var afterUnlock: (() -> Void)?
    var beforeLock: (() -> Void)?

    override func lock() {
        let action = beforeLock
        beforeLock = nil
        action?()
        super.lock()
    }

    override func unlock() {
        let action = afterUnlock
        afterUnlock = nil
        super.unlock()
        action?()
    }
}

private struct ReadinessTransport: GuestTransporting {
    let session: VSockSession

    func waitUntilGuestReady(vmID: String, timeoutSeconds: TimeInterval) throws {
        try session.waitUntilReady(timeoutSeconds: timeoutSeconds)
    }

    func guestInfo(vmID: String) -> GuestAgentInfo? {
        session.currentGuestInfo()
    }

    func sendExecRequest(vmID: String, requestData: Data, timeoutSeconds: TimeInterval) throws -> Data {
        throw GuestBridgeError.guestExecNotImplemented
    }
}

private struct ReadinessFixture {
    let lock = ReadinessLock()
    let session: VSockSession
    let channel = InMemoryVSockChannel()

    init() {
        session = VSockSession(
            vmID: "vm-ready",
            connectionToken: "test",
            workspaceRoot: "/workspace",
            port: 1024,
            lock: lock
        )
        session.attach(channel: channel)
        channel.push(json: #"{"protocol_version":"1","request_id":"hello","type":"handshake","vm_id":"vm-ready","connection_token":"test"}"#)
    }

    func ready() {
        channel.push(json: #"{"protocol_version":"1","request_id":"online","type":"ready"}"#)
    }
}

@Test(arguments: [true, false])
func vsockBootHandlesReadyAtRegistration(readyFirst: Bool) throws {
    let fixture = ReadinessFixture()
    let boot = RecordingBootDriver()
    let bridge = VSockBridge(transport: ReadinessTransport(session: fixture.session))
    let manager = VZLinuxVMManager(bootDriver: boot, guestBridge: bridge)
    if readyFirst {
        fixture.ready()
    } else {
        fixture.lock.afterUnlock = {
            #expect(fixture.session.readinessWaiterCount == 1)
            fixture.ready()
        }
    }
    let start = ContinuousClock.now
    let vm = try manager.createVM(
        vmID: fixture.session.vmID,
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 5
    )
    #expect(start.duration(to: .now) < .seconds(4))
    #expect(vm.healthy)
    #expect(vm.state == "running")
    #expect(boot.stoppedVMIDs.isEmpty)
    #expect(fixture.session.readinessWaiterCount == 0)
}

@Test func vsockReadinessRetiresTimedOutWaiters() {
    let session = ReadinessFixture().session
    for _ in 0..<128 {
        do {
            try session.waitUntilReady(timeoutSeconds: 0)
            Issue.record("unexpected readiness")
        } catch VSockSessionError.requestTimedOut(let vmID) {
            #expect(vmID == session.vmID)
        } catch {
            Issue.record(error)
        }
    }
    #expect(session.readinessWaiterCount == 0)
}

@Test(arguments: [true, false])
func vsockTimeoutLeavesOtherReadinessWaitersIntact(succeed: Bool) {
    let fixture = ReadinessFixture()
    let session = fixture.session

    func waitForTransition() {
        do {
            try session.waitUntilReady(timeoutSeconds: 5)
            #expect(succeed)
        } catch VSockSessionError.closed {
            #expect(!succeed)
        } catch {
            Issue.record(error)
        }
    }

    // Nest two callers at the release point and let a third expire. The
    // transition must signal both remaining callers before their deadlines.
    fixture.lock.afterUnlock = {
        #expect(session.readinessWaiterCount == 1)
        fixture.lock.afterUnlock = {
            #expect(session.readinessWaiterCount == 2)
            do {
                try session.waitUntilReady(timeoutSeconds: 0)
                Issue.record("expected timeout for third waiter")
            } catch VSockSessionError.requestTimedOut(let vmID) {
                #expect(vmID == session.vmID)
            } catch {
                Issue.record(error)
            }
            #expect(session.readinessWaiterCount == 2)
            if succeed {
                fixture.ready()
            } else {
                fixture.channel.fail(VSockSessionError.closed)
            }
        }
        waitForTransition()
    }
    let elapsed = ContinuousClock().measure { waitForTransition() }
    #expect(elapsed < .seconds(4))
    #expect(session.readinessWaiterCount == 0)
    waitForTransition()
}

@Test(arguments: [true, false])
func vsockClaimedWaiterReceivesPublishedResultOnTimeoutAndConcurrentAttach(succeed: Bool) {
    let fixture = ReadinessFixture()
    let session = fixture.session

    // Arm beforeLock right after waiter registration unlocks, so the publisher
    // claims the waiter and attach(channel:) resets session readiness before
    // waitUntilReady reacquires the lock after its semaphore timeout.
    fixture.lock.afterUnlock = {
        fixture.lock.beforeLock = {
            if succeed {
                fixture.ready()
            } else {
                fixture.channel.fail(VSockSessionError.closed)
            }
            session.attach(channel: InMemoryVSockChannel())
        }
    }

    do {
        try session.waitUntilReady(timeoutSeconds: 0)
        #expect(succeed)
    } catch VSockSessionError.closed {
        #expect(!succeed)
    } catch {
        Issue.record(error)
    }
    #expect(session.readinessWaiterCount == 0)
}
