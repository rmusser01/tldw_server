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
        try syncOnQueue {
            if machine.canRequestStop {
                try machine.requestStop()
            }
        }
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
    private var machines: [String: VirtualMachineControlling] = [:]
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
        let spec = try templateValidator.resolve(runtime: "vz_linux", templatePath: templatePath)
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
        var started = false
        defer {
            if !started { sessionManager.removeSession(vmID: vmID) }
        }
        let configuration = try configurationBuilder.build(
            spec: spec,
            workspacePath: workspacePath,
            guestTransport: guestTransport
        )
        let machine = try machineProvider.makeVirtualMachine(configuration: configuration)
        let resourceSnapshot = VMResourceSnapshot(
            cpuCount: configuration.cpuCount,
            memorySizeBytes: configuration.memorySize
        )
        do {
            try machine.installSocketListener(listener.listener, port: spec.vsockPort)
            let remaining = deadline.remaining
            guard remaining > 0 else {
                throw VirtualizationLinuxBootDriverError.startTimedOut("vm_start_timed_out")
            }
            try machine.start(timeoutSeconds: remaining)
            started = true
            machines[vmID] = machine
            return resourceSnapshot
        } catch {
            // A timed-out start owns any subsequent successful callback. A
            // synchronous stop here would wait behind start on the VZ queue.
            if case VirtualizationLinuxBootDriverError.startTimedOut = error { throw error }
            try? machine.stop()
            throw error
        }
    }

    func stop(vmID: String) throws {
        guard let machine = machines.removeValue(forKey: vmID) else {
            sessionManager.removeSession(vmID: vmID)
            return
        }
        try machine.stop()
        sessionManager.removeSession(vmID: vmID)
    }
}
