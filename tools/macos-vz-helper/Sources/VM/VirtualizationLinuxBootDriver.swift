import Dispatch
import Foundation
import Virtualization

protocol VirtualMachineControlling {
    func start(timeoutSeconds: TimeInterval) throws
    func stop() throws
    func installSocketListener(_ listener: VZVirtioSocketListener, port: UInt32) throws
}

protocol VirtualMachineProviding {
    func makeVirtualMachine(configuration: VZVirtualMachineConfiguration) throws -> VirtualMachineControlling
}

enum VirtualizationLinuxBootDriverError: Error {
    case socketDeviceMissing
    case startTimedOut(String)
}

func isTerminalStoppedState(_ state: VZVirtualMachine.State) -> Bool {
    state == .stopped || state == .error
}

/// Wait outside the VZ queue so it can deliver guest shutdown transitions.
/// Leave headroom inside the helper client's five-second transport deadline.
/// When cooperative shutdown cannot be requested or does not complete within
/// `gracePeriodSeconds`, escalate to a forced stop if provided.
func confirmVMStop(
    on queue: DispatchQueue,
    timeoutSeconds: TimeInterval = 3,
    gracePeriodSeconds: TimeInterval? = nil,
    isStopped: () -> Bool,
    requestIfPossible: () throws -> Bool,
    forceStopIfPossible: ((@escaping (Error?) -> Void) -> Bool)? = nil
) throws {
    let clampedTimeout = max(timeoutSeconds, 0)
    let now = DispatchTime.now()
    let deadline = now + clampedTimeout
    let effectiveGrace = gracePeriodSeconds.map { max(0, min($0, clampedTimeout)) }
        ?? min(1.0, clampedTimeout / 2)
    let forceDeadline = now + effectiveGrace
    var requested = false
    var forceAttempted = false
    while true {
        let stopped = try queue.sync {
            if isStopped() { return true }
            if !requested { requested = try requestIfPossible() }
            return false
        }
        if stopped { return }

        if let forceStop = forceStopIfPossible,
           !forceAttempted,
           (!requested || DispatchTime.now() >= forceDeadline) {
            forceAttempted = true
            let semaphore = DispatchSemaphore(value: 0)
            let resultLock = NSLock()
            var forceError: Error?
            var alreadyStopped = false
            let startedForce = queue.sync { () -> Bool in
                if isStopped() {
                    alreadyStopped = true
                    return false
                }
                return forceStop { error in
                    resultLock.lock()
                    forceError = error
                    resultLock.unlock()
                    semaphore.signal()
                }
            }
            if alreadyStopped { return }
            if startedForce {
                if semaphore.wait(timeout: deadline) == .timedOut {
                    if queue.sync(execute: isStopped) { return }
                    throw VZLinuxVMManagerError.stopUnconfirmed
                }
                resultLock.lock()
                let error = forceError
                resultLock.unlock()
                if queue.sync(execute: isStopped) { return }
                if error != nil {
                    throw VZLinuxVMManagerError.stopUnconfirmed
                }
            }
        }

        guard DispatchTime.now() < deadline else { throw VZLinuxVMManagerError.stopUnconfirmed }
        Thread.sleep(forTimeInterval: 0.02)
    }
}

/// The start callback may arrive after the caller has stopped waiting. Whoever
/// observes both success and expiry owns cleanup of this exact machine.
final class VMStartAttempt {
    private let lock = NSLock()
    private let finished = DispatchSemaphore(value: 0)
    private let discard: () -> Void
    private var result: Result<Void, Error>?
    private var expired = false

    init(discard: @escaping () -> Void) {
        self.discard = discard
    }

    func complete(_ result: Result<Void, Error>) {
        let late = lock.withLock {
            self.result = result
            return expired
        }
        if late, case .success = result { discard() }
        finished.signal()
    }

    func wait(until deadline: DispatchTime) throws {
        if finished.wait(timeout: deadline) == .timedOut || DispatchTime.now() >= deadline {
            // Completion can win the lock between wait returning and this update.
            let completed = lock.withLock {
                expired = true
                return result
            }
            if case .success? = completed { discard() }
            throw VirtualizationLinuxBootDriverError.startTimedOut("vm_start_timed_out")
        }
        try lock.withLock { try result?.get() }
    }
}

private final class VZVirtualMachineController: VirtualMachineControlling {
    private let machine: VZVirtualMachine
    private let queue: DispatchQueue
    private let queueKey = DispatchSpecificKey<Bool>()

    init(machine: VZVirtualMachine, queue: DispatchQueue) {
        self.machine = machine
        self.queue = queue
        self.queue.setSpecific(key: queueKey, value: true)
    }

    func start(timeoutSeconds: TimeInterval) throws {
        let deadline = DispatchTime.now() + max(timeoutSeconds, 0)
        let attempt = VMStartAttempt { [self] in
            queue.async { self.discardLateStart() }
        }
        queue.async {
            guard DispatchTime.now() < deadline else { return }
            self.machine.start(completionHandler: attempt.complete)
        }
        try attempt.wait(until: deadline)
    }

    // A late start was never handed to the caller. Retain the controller until
    // VZ confirms shutdown, even if a new VM has already reused the same ID.
    private func discardLateStart() {
        guard machine.state != .stopped && machine.state != .error else { return }
        if machine.canStop {
            machine.stop { [self] error in
                if error != nil { retryLateStop() }
            }
        } else {
            retryLateStop()
        }
    }

    private func retryLateStop() {
        queue.asyncAfter(deadline: .now() + 1) { self.discardLateStart() }
    }

    func stop() throws {
        guard DispatchQueue.getSpecific(key: queueKey) == nil else {
            throw VZLinuxVMManagerError.stopUnconfirmed
        }
        try confirmVMStop(
            on: queue,
            isStopped: { isTerminalStoppedState(self.machine.state) },
            requestIfPossible: {
                guard self.machine.canRequestStop else { return false }
                do {
                    try self.machine.requestStop()
                    return true
                } catch {
                    return false
                }
            },
            forceStopIfPossible: { completion in
                guard self.machine.canStop else { return false }
                self.machine.stop(completionHandler: completion)
                return true
            }
        )
    }

    func installSocketListener(_ listener: VZVirtioSocketListener, port: UInt32) throws {
        try syncOnQueue {
            guard let socketDevice = machine.socketDevices.first(where: { $0 is VZVirtioSocketDevice }) as? VZVirtioSocketDevice else {
                throw VirtualizationLinuxBootDriverError.socketDeviceMissing
            }
            socketDevice.setSocketListener(listener, forPort: port)
        }
    }

    private func syncOnQueue<T>(_ work: () throws -> T) throws -> T {
        if DispatchQueue.getSpecific(key: queueKey) == true {
            return try work()
        }
        return try queue.sync(execute: work)
    }
}

struct VZVirtualMachineProvider: VirtualMachineProviding {
    func makeVirtualMachine(configuration: VZVirtualMachineConfiguration) throws -> VirtualMachineControlling {
        try configuration.validate()
        let queue = DispatchQueue(label: "tldw.sandbox.vz.vm.\(UUID().uuidString)")
        let machine = VZVirtualMachine(configuration: configuration, queue: queue)
        return VZVirtualMachineController(machine: machine, queue: queue)
    }
}

final class VirtualizationLinuxBootDriver: VZBootDriving {
    private let templateValidator: TemplateValidator
    private let configurationBuilder: VZLinuxConfigurationBuilding
    private let machineProvider: VirtualMachineProviding
    private let sessionManager: VSockSessionManager
    private let connectionTokenFactory: () -> String

    private final class Resources {
        let disk: VMWritableDisk
        var machine: VirtualMachineControlling?
        var hasSession = false

        init(disk: VMWritableDisk) { self.disk = disk }
    }

    private let lock = NSLock()
    private var machines: [String: Resources] = [:]
    private var busy: Set<String> = []
    private let defaultWorkspaceRoot = "/workspace"

    init(
        templateValidator: TemplateValidator = TemplateValidator(),
        configurationBuilder: VZLinuxConfigurationBuilding = VZLinuxConfigurationBuilder(),
        machineProvider: VirtualMachineProviding = VZVirtualMachineProvider(),
        sessionManager: VSockSessionManager = VSockSessionManager(),
        connectionTokenFactory: @escaping () -> String = { UUID().uuidString }
    ) {
        self.templateValidator = templateValidator
        self.configurationBuilder = configurationBuilder
        self.machineProvider = machineProvider
        self.sessionManager = sessionManager
        self.connectionTokenFactory = connectionTokenFactory
    }

    @discardableResult
    func boot(vmID: String, templatePath: String, workspacePath: String, deadline: VMStartupDeadline) throws -> VMResourceSnapshot {
        try claim(vmID, creating: true)
        defer { release(vmID) }

        let spec = try templateValidator.resolve(runtime: "vz_linux", templatePath: templatePath)
        let resources = try Resources(disk: VMWritableDisk())
        lock.withLock { machines[vmID] = resources }
        do {
            try resources.disk.stage(spec)
            return try start(
                vmID: vmID, resources: resources, spec: spec,
                workspacePath: workspacePath, deadline: deadline)
        } catch VirtualizationLinuxBootDriverError.startTimedOut(let code) {
            // A timed-out start owns any subsequent successful callback. A
            // synchronous stop here would wait behind start on the VZ queue.
            resources.machine = nil
            try? dispose(vmID: vmID, resources: resources)
            throw VirtualizationLinuxBootDriverError.startTimedOut(code)
        } catch {
            do {
                try dispose(vmID: vmID, resources: resources)
            } catch {
                throw VZLinuxVMManagerError.stopUnconfirmed
            }
            throw error
        }
    }

    private func start(
        vmID: String, resources: Resources, spec: TemplateBootSpec,
        workspacePath: String, deadline: VMStartupDeadline
    ) throws -> VMResourceSnapshot {
        let guestTransport = GuestTransportMetadata(
            vmID: vmID,
            connectionToken: connectionTokenFactory(),
            hostPort: spec.vsockPort,
            workspaceRoot: defaultWorkspaceRoot
        )
        let listener = sessionManager.prepareSession(
            vmID: vmID,
            connectionToken: guestTransport.connectionToken,
            port: spec.vsockPort,
            workspaceRoot: defaultWorkspaceRoot
        )
        resources.hasSession = true
        let configuration = try configurationBuilder.build(
            spec: spec,
            writableDisk: resources.disk,
            workspacePath: workspacePath,
            guestTransport: guestTransport
        )
        let machine = try machineProvider.makeVirtualMachine(configuration: configuration)
        resources.machine = machine
        try machine.installSocketListener(listener.listener, port: spec.vsockPort)
        let remaining = deadline.remaining
        guard remaining > 0 else {
            throw VirtualizationLinuxBootDriverError.startTimedOut("vm_start_timed_out")
        }
        try machine.start(timeoutSeconds: remaining)
        return VMResourceSnapshot(cpuCount: configuration.cpuCount, memorySizeBytes: configuration.memorySize)
    }

    func stop(vmID: String) throws {
        try claim(vmID, creating: false)
        defer { release(vmID) }
        if let resources = lock.withLock({ machines[vmID] }) {
            try dispose(vmID: vmID, resources: resources)
        }
    }

    private func dispose(vmID: String, resources: Resources) throws {
        try resources.machine?.stop()
        resources.machine = nil
        if resources.hasSession {
            sessionManager.removeSession(vmID: vmID)
            resources.hasSession = false
        }
        try resources.disk.remove()
        _ = lock.withLock { machines.removeValue(forKey: vmID) }
    }

    // Serialize only operations on the same ID. Never hold this lock across VM calls.
    private func claim(_ vmID: String, creating: Bool) throws {
        try lock.withLock {
            guard !creating || machines[vmID] == nil, busy.insert(vmID).inserted else {
                throw VZLinuxVMManagerError.idConflict
            }
        }
    }

    private func release(_ vmID: String) {
        _ = lock.withLock { busy.remove(vmID) }
    }
}
