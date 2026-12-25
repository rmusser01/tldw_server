package config

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestRegisteredAgentParsesACPEntrypointFields(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	err := os.WriteFile(path, []byte(`
agents:
  default: codex
  agents:
    - type: codex
      name: Codex
      command: codex
      args: ["--display"]
      entrypoint_strategy: external_acp_adapter
      acp_command: codex-acp
      acp_args: ["--stdio"]
      adapter_source: zed-industries/codex-acp
      adapter_docs_url: https://github.com/zed-industries/codex-acp
      adapter_package: "@zed-industries/codex-acp"
      adapter_version: 0.15.0
      credential_policy: delegated_to_adapter
      runtime_backend: acp_downstream
`), 0644)
	if err != nil {
		t.Fatal(err)
	}

	cfg, err := LoadFrom(path)
	if err != nil {
		t.Fatal(err)
	}
	agent := cfg.Agents.Agents[0]

	if agent.EntrypointStrategy != "external_acp_adapter" {
		t.Fatalf("strategy = %q", agent.EntrypointStrategy)
	}
	if agent.ACPCommand != "codex-acp" {
		t.Fatalf("acp command = %q", agent.ACPCommand)
	}
	if !reflect.DeepEqual(agent.ACPArgs, []string{"--stdio"}) {
		t.Fatalf("acp args = %#v", agent.ACPArgs)
	}
	if agent.AdapterSource != "zed-industries/codex-acp" {
		t.Fatalf("adapter source = %q", agent.AdapterSource)
	}
	if agent.AdapterVersion != "0.15.0" {
		t.Fatalf("adapter version = %q", agent.AdapterVersion)
	}
	if agent.AdapterDocsURL != "https://github.com/zed-industries/codex-acp" {
		t.Fatalf("adapter docs url = %q", agent.AdapterDocsURL)
	}
	if agent.AdapterPackage != "@zed-industries/codex-acp" {
		t.Fatalf("adapter package = %q", agent.AdapterPackage)
	}
	if agent.CredentialPolicy != "delegated_to_adapter" {
		t.Fatalf("credential policy = %q", agent.CredentialPolicy)
	}
	if agent.RuntimeBackend != "acp_downstream" {
		t.Fatalf("runtime backend = %q", agent.RuntimeBackend)
	}
}

func TestBundledRunnerConfigExposesClaudeExternalAdapterProfile(t *testing.T) {
	path := filepath.Join(
		"..", "..", "..", "..",
		"tldw_Server_API",
		"Config_Files",
		"acp_runner_home",
		".tldw-agent",
		"config.yaml",
	)

	cfg, err := LoadFrom(path)
	if err != nil {
		t.Fatal(err)
	}

	var agent *RegisteredAgent
	for i := range cfg.Agents.Agents {
		if cfg.Agents.Agents[i].Type == "claude_code" {
			agent = &cfg.Agents.Agents[i]
			break
		}
	}
	if agent == nil {
		t.Fatal("claude_code profile not found in bundled runner config")
	}

	if agent.EntrypointStrategy != "external_acp_adapter" {
		t.Fatalf("strategy = %q", agent.EntrypointStrategy)
	}
	if agent.Command != "claude" {
		t.Fatalf("display command = %q", agent.Command)
	}
	if agent.ACPCommand != "claude-agent-acp" {
		t.Fatalf("acp command = %q", agent.ACPCommand)
	}
	if agent.AdapterSource != "agentclientprotocol/claude-agent-acp" {
		t.Fatalf("adapter source = %q", agent.AdapterSource)
	}
	if agent.AdapterDocsURL != "https://github.com/agentclientprotocol/claude-agent-acp" {
		t.Fatalf("adapter docs url = %q", agent.AdapterDocsURL)
	}
	if agent.AdapterPackage != "@agentclientprotocol/claude-agent-acp" {
		t.Fatalf("adapter package = %q", agent.AdapterPackage)
	}
	if agent.AdapterVersion != "0.40.0" {
		t.Fatalf("adapter version = %q", agent.AdapterVersion)
	}
	if agent.CredentialPolicy != "delegated_to_adapter" {
		t.Fatalf("credential policy = %q", agent.CredentialPolicy)
	}
	if agent.RuntimeBackend != "acp_downstream" {
		t.Fatalf("runtime backend = %q", agent.RuntimeBackend)
	}
}

func TestOptionalConfigMissingStillUsesDefaults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing.yaml")
	cfg, err := LoadFrom(path)
	if err != nil || !reflect.DeepEqual(cfg, Default()) {
		t.Fatalf("Legacy optional missing file changed: config=%v error=%v", cfg, err)
	}
	if _, err := LoadFromRequired(path); !os.IsNotExist(err) {
		t.Fatalf("Explicit missing file must return its read error: %v", err)
	}
}

func TestACPPromptOnlyConfig(t *testing.T) {
	for _, tc := range []struct {
		name, yaml string
		want       bool
		invalid    bool
	}{
		{name: "omitted", yaml: "agent: {command: stub}\n"},
		{name: "false", yaml: "acp_prompt_only: false\n"},
		{name: "true", yaml: "acp_prompt_only: true\n", want: true},
		{name: "null", yaml: "acp_prompt_only: null\n", invalid: true},
		{name: "empty value", yaml: "acp_prompt_only:\n", invalid: true},
		{name: "quoted true", yaml: "acp_prompt_only: \"true\"\n", invalid: true},
		{name: "legacy boolean", yaml: "acp_prompt_only: on\n", invalid: true},
		{name: "number", yaml: "acp_prompt_only: 1\n", invalid: true},
		{name: "collection", yaml: "acp_prompt_only: [true]\n", invalid: true},
		{name: "merged malformed option", yaml: "defaults: &d {acp_prompt_only: null}\n<<: *d\n", invalid: true},
		{name: "duplicate", yaml: "acp_prompt_only: true\nacp_prompt_only: false\n", invalid: true},
		{name: "extra document", yaml: "{}\n---\nacp_prompt_only: true\n", invalid: true},
		{name: "malformed trailing YAML", yaml: "{}\n---\nacp_prompt_only: [\n", invalid: true},
		{name: "empty document", yaml: "# No configuration\n", invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(path, []byte(tc.yaml), 0600); err != nil {
				t.Fatal(err)
			}
			cfg, err := LoadFromRequired(path)
			if tc.invalid {
				if err == nil || cfg != nil {
					t.Fatalf("malformed explicit config was accepted: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			saved := filepath.Join(t.TempDir(), "saved.yaml")
			if err := cfg.SaveTo(saved); err != nil {
				t.Fatal(err)
			}
			var flags struct {
				ACPPromptOnly bool `yaml:"acp_prompt_only"`
			}
			data, err := os.ReadFile(saved)
			if err != nil {
				t.Fatal(err)
			}
			if err := yaml.Unmarshal(data, &flags); err != nil || flags.ACPPromptOnly != tc.want {
				t.Fatalf("saved acp_prompt_only = %t, want %t (error: %v)", flags.ACPPromptOnly, tc.want, err)
			}
		})
	}
}
