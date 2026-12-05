# Separate Task155 public-tooling prerequisite. Never run locally or load a target NUPKG.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest
$script:phase = 'internal_error'
$script:held = [Collections.Generic.List[IDisposable]]::new()
$script:files = @{}
$script:assemblyRows = @{}
$script:assemblyPaths = @{}
$script:dependencyLimitReason = 'dependency_initial_record_limit'
$script:nugetHashes = @{
    'NuGet.Common.dll' = '280c339143bf998e8222e413c1f62dfab7475f33a5c480bad36122cc65faa99c'
    'NuGet.Versioning.dll' = '81c1f47edfba334d5c03d53dfcc4de610ce7eb39db19a228d71d89c671970531'
    'NuGet.Frameworks.dll' = 'bbdea0f636740f634c29996d85d3ace5c632f040c950c249939b110a9b96520b'
    'NuGet.Configuration.dll' = 'c1d9997f6ec6913139ac66c3bf0bd01fb4329ccf6b7d4f9d95e3b881b881890b'
    'NuGet.Packaging.dll' = 'a746dd7e0e4abd09460b3b601e5e7f8f044faab33814e40752ee3dbf39b77bef'
}
$receipt = [ordered]@{
    schema = 'task155-managed-signatures-v1'; status = 'refused'; reason = 'internal_error'
    policy = $null; telemetry = @{ beforeConstruction = $false; beforePackages = @(); after = $false }
    assemblies = @(); closure = @{ complete = $false; unloadedReferences = 0; scope = 'loaded-before-and-after-verification' }
    packages = @(); controls = @{ unsignedRejected = $false; unsignedCode = 'none'; integrityOriginalAccepted = $false; integrityMismatchRejected = $false; integrityCode = 'none' }
    cleanupConfirmed = $false; primaryErrorClass = 'none'
    platform = @{ powershell = $PSVersionTable.PSVersion.ToString(); dotnet = [Environment]::Version.ToString(); windows = [Environment]::OSVersion.Version.ToString() }
}
$commonLoaded = $false
$cts = $null

function Hold-PublicDll([string] $Path) {
    $full = [IO.Path]::GetFullPath($Path)
    if ($script:files.ContainsKey($full)) { return $script:files[$full] }
    $root = $null
    foreach ($candidate in @(@('sdk8', $script:sdk), @('powershell', $PSHOME), @('runtime', $script:runtime))) {
        if ($full.StartsWith($candidate[1].TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { $root = $candidate[0]; break }
    }
    if ($null -eq $root -or [IO.Path]::GetExtension($full) -ne '.dll') { throw 'Public dependency refused' }
    $item = Get-Item -LiteralPath $full
    if ($item.PSIsContainer -or $item.Length -le 0 -or $item.Length -gt 104857600) { throw 'Public dependency refused' }
    $ancestor = $item
    $depth = 0
    while ($null -ne $ancestor) {
        $depth++
        if (($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $depth -gt 32) { throw 'Public dependency refused' }
        $ancestor = if ($ancestor -is [IO.FileInfo]) { $ancestor.Directory } else { $ancestor.Parent }
    }
    $stream = [IO.File]::Open($full, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
    $script:held.Add($stream)
    if ($stream.Length -ne $item.Length -or $stream.Length -gt 104857600) { throw 'Held dependency refused' }
    $hash = [Security.Cryptography.SHA256]::Create()
    try { $digest = [Convert]::ToHexString($hash.ComputeHash($stream)).ToLowerInvariant() } finally { $hash.Dispose() }
    $stream.Position = 0
    $record = @{ path = $full; root = $root; sha256 = $digest; bytes = $stream.Length }
    $script:files[$full] = $record
    return $record
}

function Record-Assembly([Reflection.Assembly] $Assembly) {
    if ($Assembly.IsDynamic) { throw 'Dynamic verifier dependency refused' }
    $identity = $Assembly.GetName()
    $name = $identity.Name
    if ($name -notmatch '^[A-Za-z0-9_.-]{1,128}$' -or $Assembly.FullName.Length -gt 512 -or $Assembly.FullName -notmatch '^[A-Za-z0-9_.=, -]+$') { throw 'Assembly identity refused' }
    $path = [IO.Path]::GetFullPath($Assembly.Location)
    if ([IO.Path]::GetFileName($path) -cne ($name + '.dll')) { throw 'Assembly location refused' }
    $file = Hold-PublicDll $path
    $scope = 'platform'
    if ($name.StartsWith('NuGet.', [StringComparison]::Ordinal)) {
        $filename = $name + '.dll'
        if (-not $script:nugetHashes.ContainsKey($filename) -or $file.root -ne 'sdk8' -or $file.sha256 -cne $script:nugetHashes[$filename] -or $identity.Version.ToString() -cne '6.11.2.1' -or $path -ine (Join-Path $script:sdk $filename)) { throw 'NuGet family refused' }
        $scope = 'nuget-pinned'
    } elseif (-not ($name.StartsWith('System.', [StringComparison]::Ordinal) -or $name.StartsWith('Microsoft.Win32.', [StringComparison]::Ordinal) -or $name -in @('Newtonsoft.Json', 'netstandard', 'mscorlib'))) { throw 'Unreviewed dependency refused' }
    if ($script:assemblyRows.ContainsKey($name)) {
        if ($script:assemblyPaths[$name] -ine $path -or $script:assemblyRows[$name].identity -cne $Assembly.FullName) { throw 'Ambiguous dependency refused' }
        return
    }
    if ($script:assemblyRows.Count -ge 128) {
        $script:phase = $script:dependencyLimitReason
        throw 'Dependency count refused'
    }
    $script:assemblyPaths[$name] = $path
    $script:assemblyRows[$name] = @{
        name = $name; identity = $Assembly.FullName; root = $file.root; file = $name + '.dll'
        sha256 = $file.sha256; bytes = $file.bytes; scope = $scope; locationBound = $true
    }
}

function Check-LoadedClosure {
    $loaded = @([AppDomain]::CurrentDomain.GetAssemblies())
    if ($loaded.Count -gt 512) { throw 'Loaded assembly count refused' }
    $names = @{}
    foreach ($assembly in $loaded) {
        $name = $assembly.GetName().Name
        if (-not $names.ContainsKey($name)) { $names[$name] = [Collections.Generic.List[Reflection.Assembly]]::new() }
        $names[$name].Add($assembly)
        if ($name.StartsWith('NuGet.', [StringComparison]::Ordinal) -and -not $script:nugetHashes.ContainsKey($name + '.dll')) { throw 'Unexpected NuGet dependency refused' }
    }
    $queue = [Collections.Generic.List[Reflection.Assembly]]::new()
    foreach ($name in @('NuGet.Common', 'NuGet.Versioning', 'NuGet.Frameworks', 'NuGet.Configuration', 'NuGet.Packaging', 'Newtonsoft.Json', 'System.Security.Cryptography.Pkcs')) {
        if (-not $names.ContainsKey($name) -or $names[$name].Count -ne 1) { throw 'Missing or ambiguous dependency refused' }
        $queue.Add($names[$name][0])
    }
    $visited = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $unloaded = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    for ($index = 0; $index -lt $queue.Count; $index++) {
        if ($queue.Count -gt 512) { throw 'Dependency graph refused' }
        $assembly = $queue[$index]
        if (-not $visited.Add($assembly.FullName)) { continue }
        Record-Assembly $assembly
        $references = @($assembly.GetReferencedAssemblies())
        if ($references.Count -gt 128) { throw 'Reference count refused' }
        foreach ($reference in $references) {
            if ($names.ContainsKey($reference.Name)) {
                if ($names[$reference.Name].Count -ne 1) { throw 'Ambiguous loaded reference refused' }
                $queue.Add($names[$reference.Name][0])
            } else {
                [void] $unloaded.Add($reference.FullName)
                if ($unloaded.Count -gt 512) { throw 'Unloaded reference count refused' }
            }
        }
    }
    $receipt.assemblies = @($script:assemblyRows.Values | Sort-Object name)
    $receipt.closure = @{ complete = $true; unloadedReferences = $unloaded.Count; scope = 'loaded-before-and-after-verification' }
}

function Require-NullTelemetry {
    if ($null -ne [NuGet.Common.TelemetryActivity]::NuGetTelemetryService) { throw 'Telemetry service refused' }
}

function Has-ErrorIssue($Result) {
    $iterator = $Result.GetErrorIssues().GetEnumerator()
    try { return $iterator.MoveNext() } finally { if ($iterator -is [IDisposable]) { $iterator.Dispose() } }
}

function Open-Archive([string] $Path, $Pin = $null) {
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
    $script:held.Add($stream)
    $digest = $null
    if ($null -ne $Pin) {
        if ($stream.Length -ne $Pin.bytes) { throw 'Held archive size refused' }
        $hash = [Security.Cryptography.SHA512]::Create()
        try { $digest = [Convert]::ToBase64String($hash.ComputeHash($stream)) } finally { $hash.Dispose() }
        $stream.Position = 0
        if ($digest -cne $Pin.sha512) { throw 'Held archive bytes refused' }
    }
    $reader = [NuGet.Packaging.PackageArchiveReader]::new($stream, $true)
    $script:held.Add($reader)
    return @{ stream = $stream; reader = $reader; sha512 = $digest }
}

function Make-PublicUnsigned([string] $Path) {
    $stream = [IO.File]::Open($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $zip = [IO.Compression.ZipArchive]::new($stream, [IO.Compression.ZipArchiveMode]::Create, $true)
        try {
            $parts = @{
                'Task155.Unsigned.Control.nuspec' = '<?xml version="1.0"?><package><metadata><id>Task155.Unsigned.Control</id><version>1.0.0</version><authors>Task155</authors><description>Public fixed unsigned control</description></metadata></package>'
                '[Content_Types].xml' = '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="nuspec" ContentType="application/octet-stream"/></Types>'
            }
            foreach ($name in $parts.Keys) {
                $entry = $zip.CreateEntry($name, [IO.Compression.CompressionLevel]::NoCompression)
                $entryStream = $entry.Open()
                try {
                    $bytes = [Text.Encoding]::UTF8.GetBytes($parts[$name])
                    $entryStream.Write($bytes, 0, $bytes.Length)
                } finally { $entryStream.Dispose() }
            }
        } finally { $zip.Dispose() }
        if ($stream.Length -gt 4096) { throw 'Public control size refused' }
    } finally { $stream.Dispose() }
}

try {
    $script:phase = 'platform_ineligible'
    if (-not $IsWindows -or $env:GITHUB_ACTIONS -cne 'true' -or $env:GITHUB_EVENT_NAME -cne 'push' -or $env:GITHUB_REF -cne 'refs/heads/codex/uat390-391-controlled-qualification-20261203' -or $env:GITHUB_RUN_ATTEMPT -cne '1') { throw 'Hosted context refused' }
    $script:phase = 'source_mismatch'
    $inputText = [Text.StringBuilder]::new()
    $characters = [char[]]::new(1024)
    while (($count = [Console]::In.Read($characters, 0, 1024)) -gt 0) {
        if ($inputText.Length + $count -gt 16384) { throw 'Input count refused' }
        [void] $inputText.Append($characters, 0, $count)
    }
    $settingsInput = $inputText.ToString() | ConvertFrom-Json -AsHashtable -Depth 12
    if ($settingsInput.schema -cne 'task155-managed-input-v1' -or $settingsInput.Keys.Count -ne 4 -or ($settingsInput.milliseconds -isnot [long] -and $settingsInput.milliseconds -isnot [int]) -or $settingsInput.milliseconds -le 0 -or $settingsInput.milliseconds -gt 177000 -or $settingsInput.packages.Count -ne 3) { throw 'Input schema refused' }
    $cts = [Threading.CancellationTokenSource]::new([int] $settingsInput.milliseconds)
    $script:held.Add($cts)
    $tooling = [IO.Path]::GetFullPath($settingsInput.tooling)
    $temp = [IO.Path]::GetFullPath($env:RUNNER_TEMP).TrimEnd('\') + '\'
    if (-not $tooling.StartsWith($temp, [StringComparison]::OrdinalIgnoreCase) -or $tooling -ine $settingsInput.tooling -or [IO.Directory]::GetFiles($tooling).Count -ne 0 -or [IO.Directory]::GetDirectories($tooling).Count -ne 0) { throw 'Public tooling root refused' }
    $script:sdk = Join-Path $env:ProgramFiles 'dotnet\sdk\8.0.428'
    $script:runtime = [IO.Path]::GetDirectoryName([object].Assembly.Location)
    $programRoot = [IO.Path]::GetFullPath($env:ProgramFiles).TrimEnd('\') + '\'
    if (-not $PSHOME.StartsWith($programRoot, [StringComparison]::OrdinalIgnoreCase) -or -not $script:runtime.StartsWith($programRoot, [StringComparison]::OrdinalIgnoreCase)) { throw 'Public platform root refused' }
    $script:phase = 'prerequisite_missing'
    foreach ($filename in @('Newtonsoft.Json.dll', 'System.Security.Cryptography.Pkcs.dll')) {
        $file = Hold-PublicDll (Join-Path $PSHOME $filename)
        Add-Type -LiteralPath $file.path -ErrorAction Stop
    }
    foreach ($filename in @('NuGet.Common.dll', 'NuGet.Versioning.dll', 'NuGet.Frameworks.dll', 'NuGet.Configuration.dll', 'NuGet.Packaging.dll')) {
        $file = Hold-PublicDll (Join-Path $script:sdk $filename)
        if ($file.sha256 -cne $script:nugetHashes[$filename]) { throw 'Pinned verifier bytes refused' }
        Add-Type -LiteralPath $file.path -ErrorAction Stop
    }
    $commonLoaded = $true
    $script:phase = 'dependency_unbound'
    $script:dependencyLimitReason = 'dependency_initial_record_limit'
    Check-LoadedClosure
    if ([NuGet.Common.TelemetryActivity].Assembly.Location -ine (Join-Path $script:sdk 'NuGet.Common.dll') -or [NuGet.Packaging.PackageArchiveReader].Assembly.Location -ine (Join-Path $script:sdk 'NuGet.Packaging.dll')) { throw 'Actual API assembly refused' }
    $script:phase = 'telemetry_service_present'
    Require-NullTelemetry
    $receipt.telemetry.beforeConstruction = $true
    $script:phase = 'verifier_incompatible'
    $settings = [NuGet.Packaging.Signing.SignedPackageVerifierSettings]::new(
        $false, $false, $false, $false, $true, $true, $false, $true,
        [NuGet.Packaging.Signing.VerificationTarget]::All, [NuGet.Packaging.Signing.SignaturePlacement]::Any,
        [NuGet.Packaging.Signing.SignatureVerificationBehavior]::IfExists, [NuGet.Common.RevocationMode]::Online)
    $receipt.policy = @{
        allowUnsigned = $settings.AllowUnsigned; allowIllegal = $settings.AllowIllegal; allowUntrusted = $settings.AllowUntrusted
        allowIgnoreTimestamp = $settings.AllowIgnoreTimestamp; allowMultipleTimestamps = $settings.AllowMultipleTimestamps; allowNoTimestamp = $settings.AllowNoTimestamp
        allowUnknownRevocation = $settings.AllowUnknownRevocation; reportUnknownRevocation = $settings.ReportUnknownRevocation
        verificationTarget = $settings.VerificationTarget.ToString(); signaturePlacement = $settings.SignaturePlacement.ToString()
        signatureBehavior = $settings.RepositoryCountersignatureVerificationBehavior.ToString(); revocationMode = $settings.RevocationMode.ToString()
    }
    $integrity = [NuGet.Packaging.Signing.IntegrityVerificationProvider]::new()
    $trust = [NuGet.Packaging.Signing.SignatureTrustAndValidityVerificationProvider]::new($null)
    $providers = [Collections.Generic.List[NuGet.Packaging.Signing.ISignatureVerificationProvider]]::new()
    $providers.Add($integrity)
    $providers.Add($trust)
    $verifier = [NuGet.Packaging.Signing.PackageSignatureVerifier]::new($providers)
    $script:phase = 'control_failed'
    $unsignedPath = Join-Path $tooling 'public-unsigned-control.nupkg'
    Make-PublicUnsigned $unsignedPath
    $unsigned = Open-Archive $unsignedPath
    $unsignedIdentity = $unsigned.reader.GetIdentityAsync($cts.Token).GetAwaiter().GetResult()
    if ($unsignedIdentity.Id -cne 'Task155.Unsigned.Control' -or $unsignedIdentity.Version.ToNormalizedString() -cne '1.0.0' -or -not $unsigned.reader.CanVerifySignedPackages($settings)) { throw 'Unsigned control prerequisite refused' }
    Require-NullTelemetry
    $negative = $verifier.VerifySignaturesAsync($unsigned.reader, $settings, $cts.Token).GetAwaiter().GetResult()
    $unsignedResults = @($negative.Results)
    if ($negative.IsSigned -or $negative.IsValid -or $unsignedResults.Count -ne 1 -or $unsignedResults[0].GetType() -ne [NuGet.Packaging.Signing.UnsignedPackageVerificationResult] -or $unsignedResults[0].Trust -ne [NuGet.Packaging.Signing.SignatureVerificationStatus]::Disallowed) { throw 'Unsigned control verdict refused' }
    $unsignedErrors = @($unsignedResults[0].GetErrorIssues() | Select-Object -First 2)
    if ($unsignedErrors.Count -ne 1 -or $unsignedErrors[0].Code -ne [NuGet.Common.NuGetLogCode]::NU3004) { throw 'Unsigned control issue refused' }
    $receipt.controls.unsignedRejected = $true
    $receipt.controls.unsignedCode = $unsignedErrors[0].Code.ToString()
    $handler = [Net.Http.HttpClientHandler]::new()
    $script:held.Add($handler)
    $handler.AllowAutoRedirect = $false
    $handler.UseCookies = $false
    $handler.UseDefaultCredentials = $false
    $handler.AutomaticDecompression = [Net.DecompressionMethods]::None
    $handler.MaxResponseHeadersLength = 16
    $client = [Net.Http.HttpClient]::new($handler, $false)
    $script:held.Add($client)
    $client.Timeout = [Threading.Timeout]::InfiniteTimeSpan
    $ids = @('Microsoft.Windows.WDK.x64', 'Microsoft.Windows.SDK.CPP.x64', 'Microsoft.Windows.SDK.CPP')
    $labels = @('wdk', 'sdk-x64', 'sdk')
    for ($index = 0; $index -lt 3; $index++) {
        $script:phase = 'telemetry_service_present'
        Require-NullTelemetry
        $receipt.telemetry.beforePackages += $true
        $pin = $settingsInput.packages[$index]
        $expectedUrl = 'https://api.nuget.org/v3-flatcontainer/' + $ids[$index].ToLowerInvariant() + '/10.0.28000.3231/' + $ids[$index].ToLowerInvariant() + '.10.0.28000.3231.nupkg'
        $script:phase = 'source_mismatch'
        if ($pin.Keys.Count -ne 6 -or $pin.label -cne $labels[$index] -or $pin.id -cne $ids[$index] -or $pin.version -cne '10.0.28000.3231' -or $pin.url -cne $expectedUrl -or ($pin.bytes -isnot [long] -and $pin.bytes -isnot [int]) -or $pin.bytes -le 0 -or $pin.bytes -gt 536870912 -or $pin.sha512 -notmatch '^[A-Za-z0-9+/]{86}==$') { throw 'Package input refused' }
        $script:phase = 'acquisition_failed'
        $response = $client.GetAsync([uri] $expectedUrl, [Net.Http.HttpCompletionOption]::ResponseHeadersRead, $cts.Token).GetAwaiter().GetResult()
        try {
            if ([int] $response.StatusCode -ne 200 -or $response.RequestMessage.RequestUri.AbsoluteUri -cne $expectedUrl -or $response.Content.Headers.ContentLength -ne $pin.bytes -or @($response.Content.Headers.ContentEncoding).Count -ne 0) { throw 'Canonical response refused' }
            $archivePath = Join-Path $tooling ($labels[$index] + '.nupkg')
            $output = [IO.File]::Open($archivePath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
            try {
                $network = $response.Content.ReadAsStreamAsync($cts.Token).GetAwaiter().GetResult()
                try {
                    $buffer = [byte[]]::new(65536)
                    $size = 0L
                    while (($count = $network.ReadAsync($buffer, 0, $buffer.Length, $cts.Token).GetAwaiter().GetResult()) -gt 0) {
                        $size += $count
                        if ($size -gt $pin.bytes) { throw 'Canonical size refused' }
                        $output.Write($buffer, 0, $count)
                    }
                    if ($size -ne $pin.bytes) { throw 'Canonical size refused' }
                } finally { $network.Dispose() }
            } finally { $output.Dispose() }
        } finally { $response.Dispose() }
        $script:phase = 'package_mismatch'
        $archive = Open-Archive $archivePath $pin
        $digest = $archive.sha512
        $identity = $archive.reader.GetIdentityAsync($cts.Token).GetAwaiter().GetResult()
        if ($identity.Id -cne $pin.id -or $identity.Version.ToNormalizedString() -cne $pin.version) { throw 'Held archive identity refused' }
        $script:phase = 'verifier_incompatible'
        if (-not $archive.reader.CanVerifySignedPackages($settings)) { throw 'Signing unavailable' }
        $script:phase = 'signature_rejected'
        $verified = $verifier.VerifySignaturesAsync($archive.reader, $settings, $cts.Token).GetAwaiter().GetResult()
        $results = @($verified.Results)
        if (-not $verified.IsSigned -or -not $verified.IsValid -or $results.Count -ne 2) { throw 'Signature verdict refused' }
        $rows = @()
        for ($providerIndex = 0; $providerIndex -lt 2; $providerIndex++) {
            if ($results[$providerIndex].Trust -ne [NuGet.Packaging.Signing.SignatureVerificationStatus]::Valid -or (Has-ErrorIssue $results[$providerIndex])) { throw 'Provider verdict refused' }
            $rows += @{ kind = @('integrity', 'trust')[$providerIndex]; trust = $results[$providerIndex].Trust.ToString(); errors = 0 }
        }
        $receipt.packages += @{
            label = $pin.label; id = $identity.Id; version = $identity.Version.ToNormalizedString()
            bytes = $archive.stream.Length; sha512 = $digest; canVerify = $true
            signed = $verified.IsSigned; valid = $verified.IsValid; providers = $rows
        }
        if ($index -eq 0) {
            $script:phase = 'control_failed'
            Require-NullTelemetry
            $signature = $archive.reader.GetPrimarySignatureAsync($cts.Token).GetAwaiter().GetResult()
            $originalContent = [NuGet.Packaging.Signing.SignatureContent]::new([NuGet.Packaging.Signing.SigningSpecifications]::V1, $signature.SignatureContent.HashAlgorithm, $signature.SignatureContent.HashValue)
            [void] $archive.reader.ValidateIntegrityAsync($originalContent, $cts.Token).GetAwaiter().GetResult()
            $receipt.controls.integrityOriginalAccepted = $true
            $wrongHash = [Convert]::FromBase64String($signature.SignatureContent.HashValue)
            if ($wrongHash.Length -lt 1 -or $wrongHash.Length -gt 64) { throw 'Integrity control hash refused' }
            $wrongHash[0] = $wrongHash[0] -bxor 1
            $wrongContent = [NuGet.Packaging.Signing.SignatureContent]::new([NuGet.Packaging.Signing.SigningSpecifications]::V1, $signature.SignatureContent.HashAlgorithm, [Convert]::ToBase64String($wrongHash))
            $invalidCode = 'none'
            try {
                [void] $archive.reader.ValidateIntegrityAsync($wrongContent, $cts.Token).GetAwaiter().GetResult()
            } catch {
                $failure = $_.Exception
                for ($depth = 0; $depth -lt 8 -and $failure.GetType().FullName -in @('System.Management.Automation.MethodInvocationException', 'System.Management.Automation.RuntimeException', 'System.Reflection.TargetInvocationException'); $depth++) {
                    if ($null -eq $failure.InnerException) { break }
                    $failure = $failure.InnerException
                }
                if ($failure.GetType() -ne [NuGet.Packaging.Signing.SignatureException] -or $failure.Code -ne [NuGet.Common.NuGetLogCode]::NU3008) { throw 'Specific integrity mismatch not observed' }
                $invalidCode = $failure.Code.ToString()
            }
            if ($invalidCode -cne 'NU3008') { throw 'Wrong expected hash accepted' }
            $receipt.controls.integrityMismatchRejected = $true
            $receipt.controls.integrityCode = $invalidCode
        }
    }
    $script:phase = 'dependency_unbound'
    $script:dependencyLimitReason = 'dependency_final_record_limit'
    Check-LoadedClosure
    $script:phase = 'telemetry_service_present'
    Require-NullTelemetry
    $receipt.telemetry.after = $true
    $receipt.status = 'verified'
    $receipt.reason = 'none'
} catch {
    $receipt.status = 'refused'
    $receipt.reason = if ($null -ne $cts -and $cts.IsCancellationRequested) { 'timeout' } else { $script:phase }
    $receipt.assemblies = @($script:assemblyRows.Values | Sort-Object name)
} finally {
    $receipt.primaryErrorClass = $receipt.reason
    $receipt.cleanupConfirmed = $true
    for ($index = $script:held.Count - 1; $index -ge 0; $index--) {
        try { $script:held[$index].Dispose() } catch { $receipt.status = 'refused'; $receipt.reason = 'cleanup_failed'; $receipt.cleanupConfirmed = $false }
    }
    if ($commonLoaded) {
        try { Require-NullTelemetry } catch { $receipt.status = 'refused'; $receipt.reason = 'telemetry_service_present'; $receipt.telemetry.after = $false }
    }
}
$encoded = $receipt | ConvertTo-Json -Depth 12 -Compress
if ([Text.Encoding]::UTF8.GetByteCount($encoded) -gt 65536) {
    $receipt.status = 'refused'; $receipt.reason = 'capture_overflow'; $receipt.assemblies = @(); $receipt.packages = @()
    $encoded = $receipt | ConvertTo-Json -Depth 12 -Compress
}
[Console]::Out.Write($encoded)
exit $(if ($receipt.status -eq 'verified') { 0 } else { 2 })
