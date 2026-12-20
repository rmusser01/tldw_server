import Testing
@testable import MacOSVZHelperDaemon

@Test func validateHostReturnsUnavailableOnUnsupportedConfig() throws {
    let service = HelperService(hostFacts: HostFacts(isMacOS: false, isAppleSilicon: false))

    let response = service.validateHost(runtime: "vz_linux", networkPolicy: "deny_all")

    #expect(response.protocolVersion == "1")
    #expect(response.helperVersion == "0.1.0")
    #expect(response.available == false)
    #expect(response.executionMode == "none")
    #expect(response.reasons.contains("macos_host_required"))
    #expect(response.reasons.contains("apple_silicon_required"))
}

@Test func validateHostRejectsAllowlistNetworkPolicy() throws {
    let service = HelperService(hostFacts: HostFacts(isMacOS: true, isAppleSilicon: true))

    let response = service.validateHost(runtime: "vz_linux", networkPolicy: "allowlist")

    #expect(response.available == false)
    #expect(response.reasons.contains("strict_allowlist_not_supported"))
    #expect(response.details["network_policy"] == "allowlist")
}

@Test(arguments: ["x86_64", "i386", "unknown", ""])
func validateHostRejectsUnsupportedMachines(machine: String) {
    let service = HelperService(hostFacts: .detect(machine: machine))
    let response = service.validateHost(runtime: "vz_linux", networkPolicy: "deny_all")

    #expect(response.available == false)
    #expect(response.reasons == ["apple_silicon_required"])
    #expect(response.executionMode == "none")
    #expect(response.transport == nil)
}

@Test(arguments: ["arm64", "aarch64", " ARM64 "])
func validateHostAcceptsAppleSiliconMachines(machine: String) {
    let service = HelperService(hostFacts: .detect(machine: machine))
    let response = service.validateHost(runtime: "vz_linux", networkPolicy: "deny_all")

    #expect(response.available == true)
    #expect(response.reasons.isEmpty)
    #expect(response.executionMode == "real")
    #expect(response.transport == "vsock")
    #expect(response.details == ["runtime": "vz_linux", "network_policy": "deny_all"])
}

@Test func validateHostDefaultsToRunningArchitecture() {
    let response = HelperService().validateHost(runtime: "vz_linux", networkPolicy: "deny_all")

    #if arch(arm64)
        #expect(response.available == true)
    #else
        #expect(response.reasons == ["apple_silicon_required"])
    #endif
}

@Test func validateHostPreservesRuntimeAndPolicyFailuresOnIntel() {
    let service = HelperService(hostFacts: .detect(machine: "x86_64"))
    let response = service.validateHost(runtime: "unsupported", networkPolicy: "allowlist")

    #expect(response.reasons == ["runtime_unsupported", "apple_silicon_required", "strict_allowlist_not_supported"])
}
