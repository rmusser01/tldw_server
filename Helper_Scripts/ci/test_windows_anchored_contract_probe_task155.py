"""Pure controls for the finite Task155 observer; never load a Windows library."""

import base64
import contextlib
import copy
import io
import json
import struct
import unittest
from unittest import mock

import windows_anchored_contract_probe_task155 as probe

CASES = (
    "P01",
    "P02",
    "P03",
    "P04",
    "A01",
    "A02",
    "A03",
    "A04",
    "A05",
    "A06",
    "A07",
    "D01",
    "D02",
    "D03",
    "D04",
    "D05",
    "D06",
    "D07",
    "D08",
    "R01",
    "R02",
    "R03",
    "L01",
    "L02",
    "L03",
    "L04",
    "T01",
)


def passing_rows():
    """Use an independently enumerated complete inventory of closed observations."""
    return [
        {
            "case": case,
            "outcome": "PASS",
            "reason": "ok",
            "profile": "ram" if case in ("A03", "A04", "A05", "A06", "A07") else "ordinary",
            "phases": dict.fromkeys(("setup", "call", "verify", "teardown"), "PASS"),
        }
        for case in CASES
    ]


def complete_facts():
    """Represent completed independent guards, including externally verified publication."""
    return {
        "diagnosticEligible": True,
        "ordinaryEligible": True,
        "sourceIntact": True,
        "cleanupConfirmed": True,
        "outputPrivate": True,
        "publicationVerified": True,
    }


class CapsuleControls(unittest.TestCase):
    def test_incomplete_inventory_is_never_qualified(self):
        with self.assertRaises(ValueError):
            probe.build_capsule(passing_rows()[:-1], complete_facts())

    def test_complete_finite_observations_do_not_enable_a_product(self):
        value = probe.build_capsule(passing_rows(), complete_facts())
        self.assertTrue(value.get("qualified"))
        self.assertTrue(value.get("diagnosticOnly"))
        self.assertIs(value.get("nativeAcceptance"), False)
        self.assertIs(value.get("productionEnabled"), False)
        self.assertIs(value.get("g1g2PublicContractClosed"), False)

    def test_every_independent_guard_is_required(self):
        for key in complete_facts():
            with self.subTest(guard=key):
                facts = complete_facts()
                facts[key] = False
                rows = passing_rows()
                if key == "ordinaryEligible":
                    for row in rows:
                        if row["profile"] != "ram":
                            row["profile"] = "elevatedDiagnostic"
                        if row["case"] in ("D03", "D04", "D07", "D08", "R01", "R02", "R03"):
                            row.update(outcome="UNEXECUTED", reason="ordinary_token_required", profile="none")
                            row["phases"] = dict.fromkeys(row["phases"], "UNEXECUTED")
                self.assertIs(probe.build_capsule(rows, facts).get("qualified"), False)

    def test_duplicate_or_unknown_case_cannot_replace_a_required_case(self):
        for case in ("P01", "X99"):
            rows = passing_rows()
            rows[-1]["case"] = case
            with self.subTest(case=case), self.assertRaises(ValueError):
                probe.build_capsule(rows, complete_facts())

    def test_private_or_unbounded_fields_are_refused(self):
        originals = passing_rows()
        mutations = (
            {"path": "private-sentinel"},
            {"reason": "raw-exception-sentinel"},
            {"outcome": "PENDING"},
            {"profile": "unknown-profile"},
            {"phases": {"setup": "PASS"}},
            {"phases": dict.fromkeys(("setup", "call", "verify", "teardown"), "PENDING")},
        )
        for mutation in mutations:
            rows = copy.deepcopy(originals)
            rows[0].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                probe.build_capsule(rows, complete_facts())

    def test_elevated_token_cannot_dispatch_an_ordinary_case(self):
        facts = complete_facts()
        facts["ordinaryEligible"] = False
        with self.assertRaises(ValueError):
            probe.build_capsule(passing_rows(), facts)

    def test_fact_types_and_fields_are_closed(self):
        for mutation in ({"ordinaryEligible": 1}, {"tokenSid": "private-sentinel"}):
            facts = complete_facts()
            facts.update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                probe.build_capsule(passing_rows(), facts)


class ArgumentControls(unittest.TestCase):
    def test_basic_link_preserves_high_handle_bits_and_inline_utf16(self):
        value = probe.link_buffer(0x8000000000000041, "abc")
        self.assertEqual(value, b"\0" * 8 + b"A\0\0\0\0\0\0\x80" + b"\x06\0\0\0a\0b\0c\0")

    def test_short_name_keeps_the_sdk_minimum_allocation(self):
        value = probe.link_buffer(9, "a")
        self.assertEqual(len(value), 24)
        self.assertEqual(value[16:], b"\x02\0\0\0a\0\0\0")

    def test_link_rejects_replace_ex_bypass_and_unsafe_components(self):
        cases = (
            (0, "a", {}),
            (-1, "a", {}),
            (2**64 - 1, "a", {}),
            (True, "a", {}),
            (9, "", {}),
            (9, "../a", {}),
            (9, "a\\b", {}),
            (9, "a:b", {}),
            (9, "a\0b", {}),
            (9, "\ud800", {}),
            (9, "a", {"replace": True}),
            (9, "a", {"info_class": 72}),
            (9, "a", {"info_class": 57}),
        )
        for handle, name, options in cases:
            with self.subTest(handle=handle, name=ascii(name), options=options), self.assertRaises(ValueError):
                probe.link_buffer(handle, name, **options)

    def test_inspection_and_exclusive_directory_use_distinct_documented_options(self):
        self.assertEqual(probe.create_options("inspect"), (1, 0x00200020, 0x40))
        self.assertEqual(probe.create_options("create_directory"), (2, 0x21, 0x40))
        for kind, attributes in (("mixed", 0x40), ("inspect", 0x1040), ("create_directory", 0x1000)):
            with self.subTest(kind=kind, attributes=attributes), self.assertRaises(ValueError):
                probe.create_options(kind, attributes=attributes)

    def test_only_both_synchronous_success_statuses_complete(self):
        self.assertIs(probe.completed(0, 0), True)
        for status in (0x103, 0x40000000, 0xC0000035, -1073741771):
            with self.subTest(status=status):
                self.assertIs(probe.completed(status, 0), False)
                self.assertIs(probe.completed(0, status), False)
        for value in (True, 2**32, -(2**31) - 1, "0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                probe.completed(value, 0)


def private_policy():
    """Represent actual converter/readback classifications without carrying SIDs."""
    return {
        "ownerIsTokenUser": True,
        "daclPresent": True,
        "protected": True,
        "aces": (("tokenUser", 0x1F01FF, 0, 0), ("system", 0x1F01FF, 0, 0)),
    }


class PrivateCreationControls(unittest.TestCase):
    def test_precreation_refusals_never_dispatch_the_operation(self):
        mutations = (
            {"ownerIsTokenUser": False},
            {"daclPresent": False},
            {"protected": False},
            {"aces": (("everyone", 0x1F01FF, 0, 0),)},
            {"aces": (("other", 0x1F01FF, 0, 0),)},
            {"aces": private_policy()["aces"] + (("administrators", 0x1F01FF, 0, 0),)},
            {"aces": (("tokenUser", 0x1F01FF, 0x10, 0), ("system", 0x1F01FF, 0, 0))},
            {"aces": (("tokenUser", 0x1F01FF, 0, 1), ("system", 0x1F01FF, 0, 0))},
        )
        for mutation in mutations:
            calls = []
            policy = private_policy()
            policy.update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                probe.private_create(policy, lambda calls=calls: calls.append("dispatched"))
            self.assertEqual(calls, [])

    def test_valid_creation_forwards_result_and_error_identity(self):
        marker = object()
        self.assertIs(probe.private_create(private_policy(), lambda: marker), marker)
        failure = OSError("closed test error")

        def fail():
            raise failure

        with self.assertRaises(OSError) as caught:
            probe.private_create(private_policy(), fail)
        self.assertIs(caught.exception, failure)


def token_facts():
    """A limited, medium-integrity token without enabled bypass privileges."""
    return {
        "system": False,
        "effective": "PROCESS",
        "elevated": False,
        "elevationType": "LIMITED",
        "integrity": "MEDIUM",
        "administrators": "DENY_ONLY",
        "privileges": dict.fromkeys(
            ("backup", "restore", "takeOwnership", "debug", "manageVolume", "createSymlink"), "DISABLED"
        ),
    }


class TokenAndOwnershipControls(unittest.TestCase):
    def test_elevation_is_diagnostic_evidence_not_ordinary_qualification(self):
        ordinary = probe.token_eligibility(token_facts())
        self.assertEqual(ordinary, (True, True, True))
        facts = token_facts()
        facts.update(elevated=True, elevationType="FULL", integrity="HIGH", administrators="ENABLED")
        self.assertEqual(probe.token_eligibility(facts), (True, False, True))

    def test_unknown_identity_or_capability_never_admits_diagnostics(self):
        for mutation in ({"system": True}, {"effective": "IMPERSONATED"}, {"elevated": None}, {"integrity": "UNKNOWN"}):
            facts = token_facts()
            facts.update(mutation)
            with self.subTest(mutation=mutation):
                self.assertEqual(probe.token_eligibility(facts), (False, False, False))
        facts = token_facts()
        facts["privileges"]["backup"] = "UNKNOWN"
        self.assertEqual(probe.token_eligibility(facts), (False, False, False))

    def test_enabled_privileges_are_not_disabled_to_force_a_pass(self):
        for name in token_facts()["privileges"]:
            facts = token_facts()
            facts["privileges"][name] = "ENABLED"
            with self.subTest(privilege=name):
                self.assertEqual(probe.token_eligibility(facts), (True, False, name not in ("backup", "restore")))

    def test_created_and_opened_are_distinct_success_information(self):
        self.assertIs(probe.creation_completed(0, 0, 2, create=True), True)
        self.assertIs(probe.creation_completed(0, 0, 1, create=False), True)
        for information in (0, 1, 3, 4, 5):
            self.assertIs(probe.creation_completed(0, 0, information, create=True), False)
        self.assertIs(probe.creation_completed(0x103, 0, 2, create=True), False)

    def test_postcreate_owner_readback_precedes_private_bytes(self):
        events = []
        marker = object()
        bad = private_policy()
        bad["ownerIsTokenUser"] = False

        def create():
            events.append("create")
            return marker

        with self.assertRaises(ValueError):
            handle = probe.admit_private_handle(
                private_policy(), create, lambda _: bad, lambda _: events.append("close")
            )
            events.append(("private-bytes", handle))
        self.assertEqual(events, ["create", "close"])

    def test_postcreate_failure_forwards_the_same_exception_and_closes_once(self):
        marker, closed = object(), []
        failure = OSError("readback sentinel")

        def readback(_):
            raise failure

        with self.assertRaises(OSError) as caught:
            probe.admit_private_handle(private_policy(), lambda: marker, readback, closed.append)
        self.assertIs(caught.exception, failure)
        self.assertEqual(closed, [marker])

    def test_only_registered_handle_is_closed_once_with_high_bits_preserved(self):
        owned, calls = probe.OwnedHandles(), []
        handle = 0x8000000000000041
        owned.add(handle)
        self.assertIs(owned.retire(handle, lambda value: calls.append(value) or True), True)
        self.assertEqual(calls, [handle])
        with self.assertRaises(ValueError):
            owned.retire(handle, lambda value: calls.append(value))
        self.assertEqual(calls, [handle])

    def test_failed_close_is_unconfirmed_and_is_never_retried(self):
        owned = probe.OwnedHandles()
        owned.add(7)
        self.assertIs(owned.retire(7, lambda _: False), False)
        self.assertEqual(owned.unconfirmed, 1)
        with self.assertRaises(ValueError):
            owned.retire(7, lambda _: True)


def hosted_environment():
    """Supply the exact public provenance classes required by the new workflow."""
    return {
        "GITHUB_ACTIONS": "true",
        "RUNNER_OS": "Windows",
        "RUNNER_ARCH": "X64",
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": "refs/heads/codex/uat390-391-controlled-qualification-20261203",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_RUN_ID": "12345",
        "GITHUB_JOB": "probe",
        "GITHUB_REPOSITORY": "rmusser01/tldw_server",
        "GITHUB_SHA": "a" * 40,
    }


class DependencyAndAdmissionControls(unittest.TestCase):
    def test_invalid_host_or_provenance_never_admits_the_observer(self):
        good = hosted_environment()
        self.assertTrue(probe.admitted(good, "win32", (3, 12), 64))
        self.assertTrue(probe.admitted(good, "win32", (3, 13), 64))
        for platform, version, bits in (("darwin", (3, 12), 64), ("win32", (3, 11), 64), ("win32", (3, 12), 32)):
            self.assertIs(probe.admitted(good, platform, version, bits), False)
        for mutation in (
            {"GITHUB_EVENT_NAME": "workflow_dispatch"},
            {"GITHUB_REF": "refs/heads/dev"},
            {"GITHUB_RUN_ATTEMPT": "2"},
            {"GITHUB_SHA": "not-a-head"},
            {"GITHUB_REPOSITORY": "other/repository"},
        ):
            env = good | mutation
            with self.subTest(mutation=mutation):
                self.assertIs(probe.admitted(env, "win32", (3, 12), 64), False)

    def test_dependency_inputs_are_exact_public_pins_without_private_fallback(self):
        inherited = {
            "PATH": r"C:\Tools",
            "SystemRoot": r"C:\Windows",
            "CL": "/Foevil",
            "_CL_": "/Fievil",
            "NUGET_PACKAGES": "private",
            "RestoreSources": "private",
            "NuGetPackageSourceCredentials_secret": object(),
        }
        value = probe.dependency_inputs(r"C:\owned\public", inherited)
        self.assertIn("packages", value)
        packages = value["packages"]
        self.assertEqual(
            [(item["id"], item["version"]) for item in packages],
            [
                ("Microsoft.Windows.WDK.x64", "10.0.28000.3231"),
                ("Microsoft.Windows.SDK.CPP.x64", "10.0.28000.3231"),
                ("Microsoft.Windows.SDK.CPP", "10.0.28000.3231"),
            ],
        )
        self.assertEqual(
            packages[0]["url"],
            "https://api.nuget.org/v3-flatcontainer/microsoft.windows.wdk.x64/10.0.28000.3231/microsoft.windows.wdk.x64.10.0.28000.3231.nupkg",
        )
        self.assertNotIn("private", str(value))
        self.assertNotIn("CL", value["environment"])
        self.assertNotIn("_CL_", value["environment"])
        self.assertNotIn("NuGetPackageSourceCredentials_secret", value["environment"])
        for key in ("TEMP", "TMP"):
            self.assertTrue(value["environment"][key].startswith("C:\\owned\\public\\"))

    def test_archive_validation_rejects_wrong_hash_size_and_trailing_bytes(self):
        expected = base64.b64encode(
            bytes.fromhex(
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2"
                "192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
            )
        ).decode("ascii")
        self.assertIs(probe.verify_archive(io.BytesIO(b"abc"), 3, expected), True)
        for data, size, digest in (
            (b"abd", 3, expected),
            (b"abc", 2, expected),
            (b"abcd", 3, expected),
            (b"abc", 3, "bad"),
        ):
            with self.subTest(data=data, size=size), self.assertRaises(ValueError):
                probe.verify_archive(io.BytesIO(data), size, digest)


class AbiAndBufferControls(unittest.TestCase):
    def test_two_invocations_compile_two_wrappers_of_one_frozen_source(self):
        source = r"C:\observer\Helper_Scripts\ci\windows_anchored_contract_probe_task155_abi.cpp"
        value = probe.abi_inputs(
            r"C:\vc\cl.exe", source, (r"C:\vc\include", r"C:\sdk\um", r"C:\wdk\km"), r"C:\owned\public"
        )
        commands = value["commands"]
        self.assertEqual(len(commands), 2)
        self.assertEqual(len(value["wrappers"]), 2)
        for text in value["wrappers"].values():
            self.assertIn(
                '#include "C:/observer/Helper_Scripts/ci/windows_anchored_contract_probe_task155_abi.cpp"', text
            )
        changed = [(left, right) for left, right in zip(*commands) if left != right]
        self.assertEqual(changed, [("/DTASK155_EXPECT_NAME_OFFSET=20", "/DTASK155_EXPECT_NAME_OFFSET=21")])
        for command in commands:
            self.assertIn("/Zs", command)
            self.assertIn("/X", command)
            self.assertEqual(command[-2:], [r"C:\owned\public\task155_public.cpp", r"C:\owned\public\task155_nt.cpp"])
            self.assertFalse(any(arg.startswith(("/Fo", "/Fe", "/Fd", "@")) for arg in command))

    def test_unknown_compiler_or_injected_paths_are_refused(self):
        source = r"C:\observer\windows_anchored_contract_probe_task155_abi.cpp"
        for compiler, includes in ((r"C:\Windows\cmd.exe", (r"C:\sdk",)), (r"C:\vc\cl.exe", ('C:\\sdk" /Foevil',))):
            with self.subTest(compiler=compiler), self.assertRaises(ValueError):
                probe.abi_inputs(compiler, source, includes, r"C:\owned\public")

    def test_sid_pointer_is_confined_to_its_returned_buffer_without_narrowing(self):
        sid = b"\x01\x01\0\0\0\0\0\x05\x12\0\0\0"
        buffer = b"\0" * 32 + sid + b"\0" * 8
        base = 0x8000000000000000
        self.assertEqual(probe.buffered_sid(buffer, base, base + 32), sid)
        for pointer in (base - 1, base + 44, base + 128):
            with self.subTest(pointer=pointer), self.assertRaises(ValueError):
                probe.buffered_sid(buffer, base, pointer)
        with self.assertRaises(ValueError):
            probe.buffered_sid(b"\x01\x10" + b"\0" * 70, base, base)


def closed_metadata():
    """Only public provenance/hash facts and closed observed token categories."""
    return {
        "applicationHead": "5ed9317ce0a8b82dd20a65cf2ecff777718ca963",
        "observerHead": "a" * 40,
        "runId": "12345",
        "job": "probe",
        "attempt": 1,
        "python": "3.12.13",
        "build": 26100,
        "filesystem": "NTFS",
        "token": token_facts(),
        "hashes": dict.fromkeys(
            (
                "observer",
                "controls",
                "abi",
                "workflow",
                "manifest",
                "compiler",
                "headers",
                "kernel32",
                "advapi32",
                "ntdll",
                "signatureVerifier",
                "git",
            ),
            "b" * 64,
        ),
        "packages": {
            key: {
                "verified": True,
                "canonicalBytes": True,
                "headersVerified": True,
                "signatureVerification": "PASS",
                "size": size,
            }
            for key, size in (("wdk", 114848074), ("sdk-x64", 53027586), ("sdk", 160860298))
        },
        "abi": {"positive": 0, "negative": 1, "marker": True, "calls": 2},
    }


class PublicationControls(unittest.TestCase):
    def test_encoder_preserves_closed_metadata_without_product_acceptance(self):
        packet = probe.build_capsule(passing_rows(), complete_facts())
        encoded = probe.encode_result(packet, closed_metadata(), [])
        value = json.loads(encoded)
        self.assertEqual(value.get("metadata"), closed_metadata())
        self.assertIs(value.get("productionEnabled"), False)
        self.assertLessEqual(len(encoded), 262144)

    def test_unknown_private_metadata_and_extra_packet_fields_are_refused(self):
        for change in ("path", "tokenSid", "hash"):
            metadata = closed_metadata()
            if change == "path":
                metadata["path"] = "private-sentinel"
            elif change == "tokenSid":
                metadata["token"]["sid"] = "private-sentinel"
            else:
                metadata["hashes"]["compiler"] = "private-sentinel"
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.encode_result(probe.build_capsule(passing_rows(), complete_facts()), metadata, [])
        packet = probe.build_capsule(passing_rows(), complete_facts())
        packet["private"] = "private-sentinel"
        with self.assertRaises(ValueError):
            probe.encode_result(packet, closed_metadata(), [])

    def test_native_pending_or_unbounded_receipts_never_publish_as_success(self):
        event = {
            "case": "L01",
            "phase": "call",
            "api": "NtSetInformationFile",
            "status": 0x103,
            "ok": True,
            "flag": None,
            "count": None,
        }
        packet = probe.build_capsule(passing_rows(), complete_facts())
        with self.assertRaises(ValueError):
            probe.encode_result(packet, closed_metadata(), [event])
        event.update(status=0, ok=True)
        with self.assertRaises(ValueError):
            probe.encode_result(packet, closed_metadata(), [event] * 1025)


class ControllerSafetyControls(unittest.TestCase):
    def test_ram_rows_cannot_be_presented_as_native_observations(self):
        rows = passing_rows()
        rows[6]["profile"] = "ordinary"
        with self.assertRaises(ValueError):
            probe.build_capsule(rows, complete_facts())

    def test_existing_authority_is_inspect_only_and_rejects_outside_write_grants(self):
        policy = {
            "owner": "administrators",
            "daclPresent": True,
            "aces": (
                ("tokenUser", 0x1F01FF, 0x10, 0),
                ("system", 0x1F01FF, 0x10, 0),
                ("administrators", 0x1F01FF, 0x10, 0),
                ("other", 0x120089, 0x10, 0),
            ),
        }
        self.assertIs(probe.validate_authority(policy), None)
        for change in ({"owner": "other"}, {"daclPresent": False}, {"aces": policy["aces"] + (("other", 2, 0, 0),)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate_authority(policy | change)
        self.assertEqual(policy["owner"], "administrators")

    def test_ambiguous_policy_types_and_unhashable_categories_are_refused(self):
        policy = private_policy()
        policy["aces"] = (("tokenUser", 0x1F01FF, False, 0), ("system", 0x1F01FF, 0, 0))
        with self.assertRaises(ValueError):
            probe.validate_private_policy(policy)
        for field in ("outcome", "reason", "profile"):
            rows = passing_rows()
            rows[0][field] = []
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.build_capsule(rows, complete_facts())

    def test_unknown_completion_quarantines_owned_handle_instead_of_closing_it(self):
        owned, calls = probe.OwnedHandles(), []
        owned.add(9)
        owned.quarantine(9)
        with self.assertRaises(ValueError):
            owned.retire(9, lambda value: calls.append(value) or True)
        self.assertEqual(calls, [])
        self.assertEqual(owned.unconfirmed, 1)

    def test_acquisition_does_not_select_a_package_manager_or_private_provider(self):
        value = probe.dependency_inputs(
            r"C:\owned\public", {"NUGET_PLUGIN_PATHS": "private", "LOCALAPPDATA": "private"}
        )
        self.assertEqual(set(value), {"packages", "environment"})
        self.assertNotIn("private", str(value))
        self.assertTrue(
            all(
                item["url"].startswith("https://api.nuget.org/v3-flatcontainer/") and item["url"].endswith(".nupkg")
                for item in value["packages"]
            )
        )

    def test_fixed_manifest_deadlines_fit_the_original_envelope(self):
        limits = probe.case_limits()
        self.assertEqual(set(limits), set(CASES))
        self.assertLessEqual(sum(limits.values()), 785)
        self.assertTrue(all(0 < value <= 300 for value in limits.values()))


class DescriptorControls(unittest.TestCase):
    def test_actual_descriptor_parser_confines_sids_and_aces_to_owned_memory(self):
        user = b"\x01\x01\0\0\0\0\0\x05\x15\0\0\0"
        system = b"\x01\x01\0\0\0\0\0\x05\x12\0\0\0"
        aces = b"".join(struct.pack("<BBHI", 0, 0, 8 + len(sid), 0x1F01FF) + sid for sid in (user, system))
        memory = b"\0" * 20 + user + struct.pack("<BBHHH", 2, 0, 8 + len(aces), 2, 0) + aces
        base = 0x8000000000000000
        policy = probe.descriptor_policy(memory, base, base + 20, base + 32, True, user)
        self.assertEqual(policy, private_policy())
        self.assertEqual(probe.sid_string(user), "S-1-5-21")
        for broken in (memory[:-1], memory[:36] + b"\xff\xff" + memory[38:]):
            with self.subTest(broken=len(broken)), self.assertRaises(ValueError):
                probe.descriptor_policy(broken, base, base + 20, base + 32, True, user)
        with self.assertRaises(ValueError):
            probe.descriptor_policy(memory, base, base - 1, base + 32, True, user)

    def test_null_dacl_and_unknown_ace_never_become_private(self):
        sid = b"\x01\x01\0\0\0\0\0\x05\x15\0\0\0"
        memory = (
            b"\0" * 20 + sid + struct.pack("<BBHHH", 2, 0, 28, 1, 0) + struct.pack("<BBHI", 5, 0, 20, 0x1F01FF) + sid
        )
        base = 4096
        with self.assertRaises(ValueError):
            probe.descriptor_policy(memory, base, base + 20, base + 32, True, sid)
        policy = probe.descriptor_policy(memory, base, base + 20, 0, True, sid)
        with self.assertRaises(ValueError):
            probe.validate_private_policy(policy)

    def test_real_directory_admission_refuses_before_child_dispatch(self):
        identity, calls = b"I" * 24, []
        observed = {"identity": identity, "directory": True, "attributes": 0x10, "tag": 0}
        marker = object()
        self.assertIs(probe.admit_directory(observed, identity, lambda: marker), marker)
        for change in ({"directory": False}, {"tag": 0xA0000003}, {"attributes": 0x410}, {"identity": b"J" * 24}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.admit_directory(observed | change, identity, lambda: calls.append("create"))
        self.assertEqual(calls, [])

    def test_five_actual_ram_case_consumers_refuse_without_native_dispatch(self):
        rows = [probe.ram_policy_case(case) for case in ("A03", "A04", "A05", "A06", "A07")]
        self.assertEqual([row["case"] for row in rows], ["A03", "A04", "A05", "A06", "A07"])
        self.assertTrue(all(row["outcome"] == "PASS" and row["profile"] == "ram" for row in rows))


class EntryControls(unittest.TestCase):
    def test_real_entry_refuses_local_host_before_any_native_or_child_dispatch(self):
        captured = io.StringIO()
        with mock.patch.object(probe, "WindowsApi") as native, mock.patch.object(probe, "supervise_worker") as worker:
            with contextlib.redirect_stdout(captured):
                status = probe.main(environment={"GITHUB_EVENT_NAME": "workflow_dispatch"})
        self.assertNotEqual(status, 0)
        native.assert_not_called()
        worker.assert_not_called()
        capsule = json.loads(captured.getvalue())
        self.assertEqual({row["case"] for row in capsule["cases"]}, set(CASES))
        self.assertIs(capsule["qualified"], False)
        self.assertTrue(all(row["outcome"] == "UNEXECUTED" for row in capsule["cases"]))

    def test_actual_held_volume_facts_are_required_before_private_creation(self):
        self.assertIs(probe.volume_policy(3, "NTFS", 0x00400008), None)
        for kind, filesystem, flags in (
            (4, "NTFS", 0x00400008),
            (3, "ReFS", 0x00400008),
            (3, "UNKNOWN", 0),
            (3, "NTFS", 8),
            (3, "NTFS", False),
        ):
            with self.subTest(kind=kind, filesystem=filesystem, flags=flags), self.assertRaises(ValueError):
                probe.volume_policy(kind, filesystem, flags)

    def test_owned_worker_completion_requires_every_retirement_and_pipe_guard(self):
        self.assertIs(probe.worker_completed(0, False, None, True, False), True)
        for values in (
            (1, False, None, True, False),
            (0, True, None, True, False),
            (0, False, "timeout", True, False),
            (0, False, None, False, False),
            (0, False, None, True, True),
        ):
            with self.subTest(values=values):
                self.assertIs(probe.worker_completed(*values), False)

    def test_real_case_protocol_rejects_skipped_duplicate_or_unfinished_cases(self):
        progress = probe.CaseProgress()
        with self.assertRaises(ValueError):
            progress.begin("P03")
        progress.begin("P02")
        with self.assertRaises(ValueError):
            progress.begin("P03")
        with self.assertRaises(ValueError):
            progress.row("P03")
        progress.row("P02")
        with self.assertRaises(ValueError):
            progress.row("P02")
        with self.assertRaises(ValueError):
            progress.ready()

    def test_ready_requires_complete_fixed_observations_and_cannot_be_repeated(self):
        progress = probe.CaseProgress()
        native = [case for case in CASES if case not in ("P01", "A03", "A04", "A05", "A06", "A07")]
        for case in native:
            progress.begin(case)
            if case != "T01":
                progress.row(case)
        self.assertIs(progress.ready(), True)
        with self.assertRaises(ValueError):
            progress.ready()

    def test_canonical_download_response_rejects_redirects_encodings_and_wrong_lengths(self):
        expected = {"url": "https://api.nuget.org/v3-flatcontainer/a/1/a.1.nupkg", "size": 3}
        self.assertIs(probe.download_response(200, expected["url"], "3", None, expected), None)
        for status, url, length, encoding in (
            (302, expected["url"], "3", None),
            (200, "https://other.example/a", "3", None),
            (200, expected["url"], "4", None),
            (200, expected["url"], None, None),
            (200, expected["url"], "3", "gzip"),
        ):
            with self.subTest(status=status, length=length, encoding=encoding), self.assertRaises(ValueError):
                probe.download_response(status, url, length, encoding, expected)

    def test_header_selection_refuses_zip_traversal_aliases_links_and_oversized_members(self):
        self.assertEqual(
            probe.header_member("c/Include/10.0.28000.0/km/ntifs.h", 100, 0),
            ("c", "Include", "10.0.28000.0", "km", "ntifs.h"),
        )
        self.assertIsNone(probe.header_member("tools/package.exe", 100, 0))
        for name, size, mode in (
            ("../Include/ntifs.h", 1, 0),
            ("C:/Include/ntifs.h", 1, 0),
            ("c/Include/.. /ntifs.h", 1, 0),
            ("c/Include/NUL.h", 1, 0),
            ("c/Include/ntifs.h", 16 * 1024**2 + 1, 0),
            ("c/Include/ntifs.h", 1, 0o120777 << 16),
        ):
            with self.subTest(name=name, size=size), self.assertRaises(ValueError):
                probe.header_member(name, size, mode)

    def test_pinned_canonical_bytes_do_not_satisfy_the_mandatory_signature_gate(self):
        packages = {
            key: {
                "verified": False,
                "canonicalBytes": True,
                "headersVerified": True,
                "signatureVerification": "UNEXECUTED",
                "size": 3,
            }
            for key in ("wdk", "sdk-x64", "sdk")
        }
        self.assertIs(probe.package_signatures_verified(packages), False)

    def test_signature_hold_prevents_the_real_compiler_dispatch_boundary(self):
        calls = []
        packages = {
            key: {
                "verified": False,
                "canonicalBytes": True,
                "headersVerified": True,
                "signatureVerification": "UNEXECUTED",
                "size": 3,
            }
            for key in ("wdk", "sdk-x64", "sdk")
        }
        with self.assertRaises(probe.Refused) as caught:
            probe.admit_compilation(packages, lambda: calls.append("compiler"))
        self.assertEqual(caught.exception.reason, "signature_unverified")
        self.assertEqual(calls, [])

    def test_unbegun_worker_row_is_refused(self):
        with self.assertRaises(ValueError):
            probe.CaseProgress().row(None)

    def test_large_unused_library_is_never_selected_as_a_header(self):
        try:
            selection = probe.header_member("lib/public.lib", 64 * 1024**2, 0)
        except ValueError:
            selection = "refused-unused-payload"
        self.assertIsNone(selection)

    def test_dos_device_components_are_refused_before_native_dispatch(self):
        for name in ("con", "aux", "prn", "nul", "com1", "lpt9"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                probe.link_buffer(9, name)

    def test_encoder_cannot_publish_unverified_signatures_as_verified_packages(self):
        metadata = closed_metadata()
        metadata["packages"]["wdk"]["signatureVerification"] = "UNEXECUTED"
        with self.assertRaises(ValueError):
            probe.encode_result(probe.build_capsule(passing_rows(), complete_facts()), metadata, [])

    def test_any_unknown_inflight_call_holds_all_parent_handles_for_process_retirement(self):
        owned, calls = probe.OwnedHandles(), []
        owned.add(9)
        owned.inflight = True
        with self.assertRaises(ValueError):
            owned.retire(9, lambda handle: calls.append(handle) or True)
        self.assertEqual(calls, [])

    def test_live_official_feed_base_must_match_the_frozen_canonical_source(self):
        entry = {"@type": "PackageBaseAddress/3.0.0", "@id": "https://api.nuget.org/v3-flatcontainer/"}
        self.assertEqual(probe.feed_base({"version": "3.0.0", "resources": [entry]}), entry["@id"])
        for entries in ([], [entry, entry], [entry | {"@id": "https://other.example/"}]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                probe.feed_base({"version": "3.0.0", "resources": entries})


if __name__ == "__main__":
    unittest.main()
