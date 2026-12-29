package acp

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/mcp/tools"
	"github.com/tldw/tldw-agent/internal/workspace"
)

const (
	defaultProtocolVersion = 1
	runnerName             = "tldw-agent-runner"
	runnerVersion          = "0.1.0"
)

var envPlaceholderPattern = regexp.MustCompile(`\$\{([A-Za-z0-9_]+)\}`)

type Runner struct {
	cfg        *config.Config
	promptOnly bool
	upstream   *Conn

	sessions     map[string]*Session
	sessionsMu   sync.Mutex
	shuttingDown bool
	bootstrapWg  sync.WaitGroup
	spawnFunc    func(config.AgentConfig) (*Conn, *exec.Cmd, error)
	lookPathFunc func(string) (string, error)
	capsMu       sync.Mutex
	cachedCaps   map[string]interface{}
}

type Session struct {
	id            string
	downstream    *Conn
	process       *exec.Cmd
	capabilities  map[string]interface{}
	workspace     *workspace.Session
	fsTools       *tools.FSTools
	searchTools   *tools.SearchTools
	gitTools      *tools.GitTools
	terminal      *TerminalManager
	cleanupOnce   sync.Once
	promptMu      sync.Mutex
	activePrompt  *sessionPromptOperation
	pendingCancel *pendingPromptCancel
	nextGen       int64
	closed        bool
}

type pendingPromptCancel struct {
	params sessionPromptParams
	raw    json.RawMessage
}

type sessionPromptOperation struct {
	attemptID         string
	generation        int64
	ctx               context.Context
	cancel            context.CancelFunc
	done              chan struct{}
	nativeRelayClosed bool
	stop              chan json.RawMessage
}

func (s *Session) currentPrompt() *sessionPromptOperation {
	s.promptMu.Lock()
	defer s.promptMu.Unlock()
	return s.activePrompt
}

func (s *Session) cancelPrompt() {
	s.promptMu.Lock()
	defer s.promptMu.Unlock()
	if s.activePrompt != nil {
		s.activePrompt.cancel()
	}
}

// Queue Stop on the active prompt, never on the shared upstream reader.
// Holding promptMu makes claiming a stop atomic with matching the attempt.
func (s *Session) stopPrompt(params sessionPromptParams, raw json.RawMessage) {
	s.promptMu.Lock()
	defer s.promptMu.Unlock()
	if s.closed {
		return
	}
	op := s.activePrompt
	if op == nil {
		// Preserve only explicitly scoped cancels for a future/in-flight prompt;
		// ignore stale generations and unscoped cancels so idle cancels cannot
		// poison the next unrelated session/prompt.
		if params.Generation > 0 && params.Generation <= s.nextGen {
			return
		}
		if params.Generation <= 0 && params.AttemptID == "" {
			return
		}
		s.pendingCancel = &pendingPromptCancel{
			params: params,
			raw:    append(json.RawMessage(nil), raw...),
		}
		return
	}
	if op.nativeRelayClosed || op.ctx.Err() != nil {
		return
	}
	if params.Generation > 0 && op.generation != params.Generation {
		return
	}
	if params.AttemptID != "" && op.attemptID != "" && op.attemptID != params.AttemptID {
		return
	}
	op.stop <- raw
	op.cancel()
}

// Linearize the last authority check with the synchronous local effect. Never
// hold this lock during a permission or downstream RPC wait.
func (s *Session) runDirectTool(operation *sessionPromptOperation, id json.RawMessage, action func() (*RPCResponse, error)) (*RPCResponse, error) {
	s.promptMu.Lock()
	defer s.promptMu.Unlock()
	if s.closed || s.activePrompt != operation || (operation != nil && operation.ctx.Err() != nil) {
		return NewErrorResponse(id, ErrInvalidReq, "tool operation no longer active"), nil
	}
	return action()
}

func NewRunner(cfg *config.Config) *Runner {
	runner := &Runner{
		cfg:        cfg,
		promptOnly: cfg.ACPPromptOnly,
		sessions:   make(map[string]*Session),
	}
	runner.spawnFunc = runner.spawnDownstream
	runner.lookPathFunc = exec.LookPath
	return runner
}

func (r *Runner) SetSpawnFunc(spawn func(config.AgentConfig) (*Conn, *exec.Cmd, error)) {
	r.spawnFunc = spawn
}

func (r *Runner) SetLookPathFunc(lookPath func(string) (string, error)) {
	r.lookPathFunc = lookPath
}

func (r *Runner) Run(stdin io.Reader, stdout io.Writer) error {
	r.upstream = NewConn(stdin, stdout)
	r.upstream.SetHandler(r.handleUpstreamRequest)
	r.upstream.SetNotificationHandler(r.handleUpstreamNotification)

	err := r.upstream.Run()
	r.shutdown()
	return err
}

func (r *Runner) handleUpstreamNotification(msg *RPCMessage) {
	if msg.Method == "session/cancel" {
		_, _ = r.handleSessionCancel(msg)
	}
}

func (r *Runner) handleUpstreamRequest(msg *RPCMessage) (*RPCResponse, error) {
	if msg.JSONRPC != "" && msg.JSONRPC != JSONRPCVersion {
		return NewErrorResponse(msg.ID, ErrInvalidReq, "unsupported jsonrpc version"), nil
	}

	switch msg.Method {
	case "initialize":
		return r.handleInitialize(msg)
	case "agent/list":
		return r.handleAgentList(msg)
	case "session/new":
		return r.handleSessionNew(msg)
	case "session/prompt":
		return r.handleSessionPrompt(msg)
	case "session/cancel":
		return r.handleSessionCancel(msg)
	case "session/steer", "session/redirect":
		return r.handleSessionControlForward(msg)
	case "session/close", "_tldw/session/close":
		return r.handleSessionClose(msg)
	case "session/load":
		return NewErrorResponse(msg.ID, ErrMethodNotFound, "session/load not supported"), nil
	default:
		return NewErrorResponse(msg.ID, ErrMethodNotFound, "method not found"), nil
	}
}

func (r *Runner) handleInitialize(msg *RPCMessage) (*RPCResponse, error) {
	agentCapabilities := r.buildAgentCapabilities()
	result := map[string]interface{}{
		"protocolVersion":   defaultProtocolVersion,
		"agentCapabilities": agentCapabilities,
		"agentInfo": map[string]string{
			"name":    runnerName,
			"title":   "TLDW ACP Runner",
			"version": runnerVersion,
		},
		"authMethods": []interface{}{},
	}

	return NewResultResponse(msg.ID, result), nil
}

type agentListItem struct {
	Type               string   `json:"type"`
	Name               string   `json:"name"`
	Description        string   `json:"description"`
	IsConfigured       bool     `json:"isConfigured"`
	RequiresAPIKey     string   `json:"requiresApiKey,omitempty"`
	EntrypointStrategy string   `json:"entrypoint_strategy,omitempty"`
	ACPCommand         string   `json:"acp_command,omitempty"`
	ACPArgs            []string `json:"acp_args,omitempty"`
	AdapterSource      string   `json:"adapter_source,omitempty"`
	AdapterDocsURL     string   `json:"adapter_docs_url,omitempty"`
	AdapterPackage     string   `json:"adapter_package,omitempty"`
	AdapterVersion     string   `json:"adapter_version,omitempty"`
	CredentialPolicy   string   `json:"credential_policy,omitempty"`
	RuntimeBackend     string   `json:"runtime_backend,omitempty"`
	DisplayCommand     string   `json:"display_command,omitempty"`
	DisplayBinaryFound bool     `json:"display_binary_found"`
	AdapterFound       bool     `json:"adapter_found"`
	CredentialState    string   `json:"credential_state,omitempty"`
	ProbeState         string   `json:"probe_state,omitempty"`
	PrimaryBlocker     string   `json:"primary_blocker,omitempty"`
	Blockers           []string `json:"blockers,omitempty"`
	StatusMessage      string   `json:"status_message,omitempty"`
}

type agentListResponse struct {
	Agents           []agentListItem `json:"agents"`
	DefaultAgentType string          `json:"defaultAgentType"`
}

func (r *Runner) handleAgentList(msg *RPCMessage) (*RPCResponse, error) {
	entries, defaultType := r.getAgentEntries()
	items := make([]agentListItem, 0, len(entries))
	for _, entry := range entries {
		readiness := r.passiveAgentReadiness(entry)
		items = append(items, agentListItem{
			Type:               entry.Type,
			Name:               entry.Name,
			Description:        entry.Description,
			IsConfigured:       readiness.IsConfigured,
			RequiresAPIKey:     entry.RequiresAPIKey,
			EntrypointStrategy: readiness.EntrypointStrategy,
			ACPCommand:         entry.ACPCommand,
			ACPArgs:            entry.ACPArgs,
			AdapterSource:      entry.AdapterSource,
			AdapterDocsURL:     entry.AdapterDocsURL,
			AdapterPackage:     entry.AdapterPackage,
			AdapterVersion:     entry.AdapterVersion,
			CredentialPolicy:   entry.CredentialPolicy,
			RuntimeBackend:     entry.RuntimeBackend,
			DisplayCommand:     readiness.DisplayCommand,
			DisplayBinaryFound: readiness.DisplayBinaryFound,
			AdapterFound:       readiness.AdapterFound,
			CredentialState:    readiness.CredentialState,
			ProbeState:         readiness.ProbeState,
			PrimaryBlocker:     readiness.PrimaryBlocker,
			Blockers:           readiness.Blockers,
			StatusMessage:      readiness.StatusMessage,
		})
	}
	return NewResultResponse(msg.ID, agentListResponse{
		Agents:           items,
		DefaultAgentType: defaultType,
	}), nil
}

type sessionNewParams struct {
	Cwd       string `json:"cwd"`
	AgentType string `json:"agentType"`
}

func (r *Runner) handleSessionNew(msg *RPCMessage) (*RPCResponse, error) {
	var params sessionNewParams
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid session/new params"), nil
	}
	if params.Cwd == "" || !filepath.IsAbs(params.Cwd) {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "cwd must be an absolute path"), nil
	}

	var downstreamParams json.RawMessage
	if r.promptOnly {
		safeParams, err := promptOnlySessionNewParams(msg.Params, params.Cwd)
		if err != nil {
			return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
		}
		downstreamParams = safeParams
	}

	agentEntry, err := r.resolveAgentEntry(params.AgentType)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	ws := workspace.NewSession(r.cfg)
	if err := ws.SetRoot(params.Cwd); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, fmt.Sprintf("invalid cwd: %v", err)), nil
	}

	agentCfg, err := resolveLaunchAgentConfig(agentEntry)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	if r.upstream == nil {
		return NewErrorResponse(msg.ID, ErrInternal, "upstream unavailable"), nil
	}
	owner := r.upstream.lifetime
	r.sessionsMu.Lock()
	if r.shuttingDown || owner.Err() != nil {
		r.sessionsMu.Unlock()
		return NewErrorResponse(msg.ID, ErrInternal, "upstream closed"), nil
	}
	r.bootstrapWg.Add(1)
	r.sessionsMu.Unlock()
	defer r.bootstrapWg.Done()

	downstream, cmd, err := r.spawnFunc(agentCfg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}

	// During bootstrap the child is not yet in the session map. Tie it to
	// the upstream transport until shutdown can find it by session ID.
	stop := context.AfterFunc(owner, func() { downstream.markClosed(ErrConnectionClosed) })
	published := false
	runErr := make(chan error, 1)
	session := &Session{
		downstream:  downstream,
		process:     cmd,
		workspace:   ws,
		fsTools:     tools.NewFSTools(r.cfg, ws),
		searchTools: tools.NewSearchTools(r.cfg, ws),
		gitTools:    tools.NewGitTools(r.cfg, ws),
		terminal:    NewTerminalManager(r.cfg, ws),
	}

	defer func() {
		stop()
		if !published {
			r.cleanupSession(session)
		}
	}()

	downstream.SetHandler(func(req *RPCMessage) (*RPCResponse, error) {
		return r.handleDownstreamRequest(session, req)
	})
	downstream.SetNotificationHandler(func(note *RPCMessage) {
		r.handleDownstreamNotification(session, note)
	})

	go func() {
		runErr <- downstream.Run()
	}()

	initParams := map[string]interface{}{
		"protocolVersion": defaultProtocolVersion,
		"clientCapabilities": map[string]interface{}{
			"fs": map[string]bool{
				"readTextFile":  !r.promptOnly,
				"writeTextFile": !r.promptOnly,
			},
			"terminal": !r.promptOnly && r.cfg.Execution.Enabled,
		},
		"clientInfo": map[string]string{
			"name":    runnerName,
			"title":   "TLDW ACP Runner",
			"version": runnerVersion,
		},
	}

	initCtx, initCancel := context.WithTimeout(owner, 30*time.Second)
	defer initCancel()
	initResp, err := downstream.Call(initCtx, "initialize", initParams)
	if err != nil {
		downstream.markClosed(err)
		return NewErrorResponse(msg.ID, ErrInternal, fmt.Sprintf("downstream initialize failed: %v", err)), nil
	}
	if initResp != nil && initResp.Error != nil {
		return &RPCResponse{JSONRPC: JSONRPCVersion, ID: msg.ID, Error: initResp.Error}, nil
	}
	if initResp != nil && initResp.Result != nil {
		session.capabilities = parseAgentCapabilities(initResp.Result)
		if session.capabilities != nil {
			r.setCachedCapabilities(session.capabilities)
		}
	}

	if !r.promptOnly {
		if err := validateSessionNewMCPTransports(msg.Params, session.capabilities); err != nil {
			return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
		}
		downstreamParams, err = stripSessionRoutingParams(msg.Params)
		if err != nil {
			return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid session/new params"), nil
		}
	}

	newCtx, newCancel := context.WithTimeout(owner, 30*time.Second)
	defer newCancel()
	resp, err := downstream.CallRaw(newCtx, "session/new", downstreamParams)
	if err != nil {
		downstream.markClosed(err)
		return NewErrorResponse(msg.ID, ErrInternal, fmt.Sprintf("downstream session/new failed: %v", err)), nil
	}
	if resp.Error != nil {
		return &RPCResponse{JSONRPC: JSONRPCVersion, ID: msg.ID, Error: resp.Error}, nil
	}

	var sessionResult struct {
		SessionID string `json:"sessionId"`
	}
	if err := json.Unmarshal(resp.Result, &sessionResult); err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, "invalid downstream session/new result"), nil
	}
	if sessionResult.SessionID == "" {
		return NewErrorResponse(msg.ID, ErrInternal, "missing downstream sessionId"), nil
	}

	r.sessionsMu.Lock()
	if owner.Err() != nil {
		r.sessionsMu.Unlock()
		return nil, ErrConnectionClosed
	}
	if r.shuttingDown || r.sessions[sessionResult.SessionID] != nil {
		r.sessionsMu.Unlock()
		return NewErrorResponse(msg.ID, ErrInternal, "runner shutting down or session already registered"), nil
	}
	session.id = sessionResult.SessionID
	r.sessions[session.id] = session
	published = true
	r.sessionsMu.Unlock()
	go func() {
		<-runErr
		r.cleanupSession(session)
	}()

	return NewResultResponse(msg.ID, json.RawMessage(resp.Result)), nil
}

func stripSessionRoutingParams(raw json.RawMessage) (json.RawMessage, error) {
	// RawMessage preserves downstream-owned values without decoding nested payloads.
	var params map[string]json.RawMessage
	if err := json.Unmarshal(raw, &params); err != nil {
		return nil, err
	}
	delete(params, "agentType")
	return json.Marshal(params)
}

type emptyMCPServers struct{}

func (*emptyMCPServers) UnmarshalJSON(raw []byte) error {
	// Validate each occurrence so a duplicate empty list cannot mask an injection.
	var servers []json.RawMessage
	if err := json.Unmarshal(raw, &servers); err != nil || servers == nil || len(servers) != 0 {
		return fmt.Errorf("mcpServers must be an empty array")
	}
	return nil
}

func promptOnlySessionNewParams(raw json.RawMessage, cwd string) (json.RawMessage, error) {
	var params struct {
		sessionNewParams
		MCPServers emptyMCPServers `json:"mcpServers"`
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&params); err != nil {
		return nil, fmt.Errorf("prompt-only session/new accepts only cwd, agentType and an empty mcpServers array")
	}
	return json.Marshal(map[string]interface{}{"cwd": cwd, "mcpServers": []struct{}{}})
}

type sessionPromptParams struct {
	SessionID  string `json:"sessionId"`
	AttemptID  string `json:"attemptId,omitempty"`
	Generation int64  `json:"generation,omitempty"`
}

func (r *Runner) handleSessionPrompt(msg *RPCMessage) (*RPCResponse, error) {
	var params sessionPromptParams
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid session/prompt params"), nil
	}

	session := r.getSession(params.SessionID)
	if session == nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "unknown session"), nil
	}

	if r.upstream == nil {
		return NewErrorResponse(msg.ID, ErrInternal, "upstream unavailable"), nil
	}
	session.promptMu.Lock()
	if session.closed || session.activePrompt != nil {
		session.promptMu.Unlock()
		return NewErrorResponse(msg.ID, ErrInvalidReq, "session prompt already active"), nil
	}
	session.nextGen++
	gen := params.Generation
	if gen <= 0 {
		gen = session.nextGen
	} else if gen > session.nextGen {
		session.nextGen = gen
	}
	ctx, cancel := context.WithCancel(r.upstream.lifetime)
	operation := &sessionPromptOperation{
		attemptID:  params.AttemptID,
		generation: gen,
		ctx:        ctx,
		cancel:     cancel,
		done:       make(chan struct{}),
		stop:       make(chan json.RawMessage, 1),
	}
	session.activePrompt = operation
	if pc := session.pendingCancel; pc != nil {
		session.pendingCancel = nil
		genMatch := pc.params.Generation <= 0 || pc.params.Generation == operation.generation
		attemptMatch := pc.params.AttemptID == "" || (operation.attemptID != "" && pc.params.AttemptID == operation.attemptID)
		scopedMatch := (pc.params.Generation > 0 && pc.params.Generation == operation.generation) ||
			(pc.params.AttemptID != "" && operation.attemptID != "" && pc.params.AttemptID == operation.attemptID)
		if genMatch && attemptMatch && scopedMatch {
			operation.stop <- pc.raw
			operation.cancel()
		}
	}
	session.promptMu.Unlock()
	defer func() {
		operation.cancel()
		session.promptMu.Lock()
		session.activePrompt = nil
		close(operation.done)
		session.promptMu.Unlock()
	}()
	// Conn already runs this handler in a bounded worker. Stop cancels
	// permission waits, while the downstream response/EOF admits a successor.
	resp, err := session.downstream.callWithStop(r.upstream.lifetime, "session/prompt", msg.Params, func() {
		session.promptMu.Lock()
		operation.nativeRelayClosed = true
		session.promptMu.Unlock()
	}, operation.stop)
	if err != nil || resp == nil {
		return NewErrorResponse(msg.ID, ErrInternal, fmt.Sprintf("downstream session/prompt failed: %v", err)), nil
	}
	if resp.Error != nil {
		return &RPCResponse{JSONRPC: JSONRPCVersion, ID: msg.ID, Error: resp.Error}, nil
	}
	return NewResultResponse(msg.ID, json.RawMessage(resp.Result)), nil
}

func (r *Runner) handleSessionCancel(msg *RPCMessage) (*RPCResponse, error) {
	var params sessionPromptParams
	if err := json.Unmarshal(msg.Params, &params); err == nil {
		if session := r.getSession(params.SessionID); session != nil {
			session.stopPrompt(params, msg.Params)
		}
	}

	if len(msg.ID) == 0 || string(msg.ID) == "null" {
		return nil, nil
	}
	return NewResultResponse(msg.ID, nil), nil
}

func (r *Runner) handleSessionControlForward(msg *RPCMessage) (*RPCResponse, error) {
	var params sessionPromptParams
	if err := json.Unmarshal(msg.Params, &params); err != nil || params.SessionID == "" {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid control params"), nil
	}
	session := r.getSession(params.SessionID)
	if session == nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "unknown session"), nil
	}
	callCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	resp, err := session.downstream.CallRaw(callCtx, msg.Method, msg.Params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, fmt.Sprintf("downstream %s failed: %v", msg.Method, err)), nil
	}
	if resp != nil && resp.Error != nil {
		return &RPCResponse{JSONRPC: JSONRPCVersion, ID: msg.ID, Error: resp.Error}, nil
	}
	if resp != nil && len(resp.Result) > 0 {
		return NewResultResponse(msg.ID, json.RawMessage(resp.Result)), nil
	}
	return NewResultResponse(msg.ID, map[string]bool{"accepted": true}), nil
}

func (r *Runner) handleSessionClose(msg *RPCMessage) (*RPCResponse, error) {
	var params sessionPromptParams
	if err := json.Unmarshal(msg.Params, &params); err != nil || params.SessionID == "" {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid session/close params"), nil
	}

	session := r.getSession(params.SessionID)
	if session != nil {
		defer r.cleanupSession(session)
		alreadyCancelled := false
		if cur := session.currentPrompt(); cur != nil && cur.ctx.Err() != nil {
			alreadyCancelled = true
		}
		session.cancelPrompt()
		closeCtx, closeCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer closeCancel()
		stopClose := context.AfterFunc(closeCtx, func() {
			session.downstream.markClosed(closeCtx.Err())
		})
		defer stopClose()
		if capabilityEnabled(session.capabilities, "sessionCapabilities", "close") {
			resp, err := session.downstream.CallRaw(closeCtx, "session/close", msg.Params)
			if err != nil {
				return NewErrorResponse(msg.ID, ErrInternal, fmt.Sprintf("downstream session/close failed: %v", err)), nil
			}
			if resp != nil && resp.Error != nil && resp.Error.Code != ErrMethodNotFound {
				return &RPCResponse{JSONRPC: JSONRPCVersion, ID: msg.ID, Error: resp.Error}, nil
			}
		} else if !alreadyCancelled {
			_ = session.downstream.NotifyRaw("session/cancel", msg.Params)
		}
	}
	return NewResultResponse(msg.ID, nil), nil
}

func (r *Runner) getAgentEntries() ([]config.RegisteredAgent, string) {
	registry := r.cfg.Agents.Agents
	if len(registry) > 0 {
		return registry, defaultAgentType(registry, r.cfg.Agents.Default)
	}

	legacy := config.RegisteredAgent{
		Type:        "custom",
		Name:        "Custom Agent",
		Description: "Configured via tldw-agent agent.* settings",
		Command:     r.cfg.Agent.Command,
		Args:        r.cfg.Agent.Args,
		Env:         r.cfg.Agent.Env,
	}
	return []config.RegisteredAgent{legacy}, legacy.Type
}

func defaultAgentType(entries []config.RegisteredAgent, configuredDefault string) string {
	if len(entries) == 0 {
		return ""
	}
	if configuredDefault != "" && agentTypeExists(entries, configuredDefault) {
		for _, entry := range entries {
			if entry.Type == configuredDefault && strings.TrimSpace(entry.Command) != "" {
				return configuredDefault
			}
		}
	}
	for _, entry := range entries {
		if strings.TrimSpace(entry.Command) != "" {
			return entry.Type
		}
	}
	if configuredDefault != "" && agentTypeExists(entries, configuredDefault) {
		return configuredDefault
	}
	return entries[0].Type
}

func (r *Runner) resolveAgentEntry(agentType string) (config.RegisteredAgent, error) {
	entries, defaultType := r.getAgentEntries()
	targetType := agentType
	if targetType == "" {
		targetType = defaultType
	}
	for _, entry := range entries {
		if entry.Type == targetType {
			return entry, nil
		}
	}
	return config.RegisteredAgent{}, fmt.Errorf("unknown agent type: %s", targetType)
}

func agentTypeExists(entries []config.RegisteredAgent, agentType string) bool {
	for _, entry := range entries {
		if entry.Type == agentType {
			return true
		}
	}
	return false
}

func (r *Runner) buildAgentCapabilities() map[string]interface{} {
	base := defaultAgentCapabilities()
	cached := r.getCachedCapabilities()
	if cached == nil {
		return base
	}

	merged := copyMap(base)
	if promptCaps, ok := cached["promptCapabilities"]; ok {
		merged["promptCapabilities"] = promptCaps
	}
	if mcpCaps, ok := cached["mcpCapabilities"]; ok && !r.promptOnly {
		merged["mcpCapabilities"] = mcpCaps
	}
	if sessionCaps, ok := cached["sessionCapabilities"]; ok {
		merged["sessionCapabilities"] = sessionCaps
	}
	merged["loadSession"] = false
	return merged
}

func resolveLaunchAgentConfig(entry config.RegisteredAgent) (config.AgentConfig, error) {
	strategy := strings.TrimSpace(entry.EntrypointStrategy)
	if strategy == "" {
		strategy = "native_acp"
	}

	switch strategy {
	case "native_acp":
		if strings.TrimSpace(entry.ACPCommand) != "" {
			return config.AgentConfig{
				Command: entry.ACPCommand,
				Args:    entry.ACPArgs,
				Env:     expandAgentEnv(entry.Env),
			}, nil
		}
		if strings.TrimSpace(entry.Command) == "" {
			return config.AgentConfig{}, fmt.Errorf("agent.command is required")
		}
		return config.AgentConfig{
			Command: entry.Command,
			Args:    entry.Args,
			Env:     expandAgentEnv(entry.Env),
		}, nil
	case "external_acp_adapter":
		if strings.TrimSpace(entry.ACPCommand) == "" {
			return config.AgentConfig{}, fmt.Errorf("agent.acp_command is required for external_acp_adapter")
		}
		return config.AgentConfig{
			Command: entry.ACPCommand,
			Args:    entry.ACPArgs,
			Env:     expandAgentEnv(entry.Env),
		}, nil
	default:
		return config.AgentConfig{}, fmt.Errorf("agent strategy %q is not launchable by ACP downstream runner", strategy)
	}
}

type agentReadiness struct {
	IsConfigured       bool
	EntrypointStrategy string
	DisplayCommand     string
	DisplayBinaryFound bool
	AdapterFound       bool
	CredentialState    string
	ProbeState         string
	PrimaryBlocker     string
	Blockers           []string
	StatusMessage      string
}

func (r *Runner) passiveAgentReadiness(entry config.RegisteredAgent) agentReadiness {
	strategy := strings.TrimSpace(entry.EntrypointStrategy)
	if strategy == "" {
		strategy = "native_acp"
	}
	readiness := agentReadiness{
		EntrypointStrategy: strategy,
		DisplayCommand:     entry.Command,
		CredentialState:    passiveCredentialState(entry),
		ProbeState:         "ready_to_probe",
		StatusMessage:      "Configured ACP entrypoint is ready for a bounded initialize probe.",
	}

	if strings.TrimSpace(entry.Command) != "" {
		readiness.DisplayBinaryFound = r.commandExists(entry.Command)
	}

	var blockers []string
	if readiness.CredentialState == "missing" {
		blockers = append(blockers, "credentials_missing")
	}
	acpCommand := strings.TrimSpace(entry.ACPCommand)
	switch strategy {
	case "native_acp":
		if acpCommand == "" {
			acpCommand = strings.TrimSpace(entry.Command)
		}
		if acpCommand == "" {
			blockers = append(blockers, "entrypoint_strategy_missing")
		} else if !r.commandExists(acpCommand) {
			blockers = append(blockers, "binary_missing")
		}
	case "external_acp_adapter":
		if acpCommand == "" {
			blockers = append(blockers, "entrypoint_strategy_missing")
		} else {
			readiness.AdapterFound = r.commandExists(acpCommand)
			if isMutableAdapterInvocation(acpCommand, entry.ACPArgs) {
				blockers = append(blockers, "mutable_adapter_invocation")
			}
			if !readiness.AdapterFound {
				blockers = append(blockers, "adapter_missing")
			}
		}
		if strings.TrimSpace(entry.Command) != "" && !readiness.DisplayBinaryFound {
			blockers = append(blockers, "agent_binary_missing")
		}
	case "documented_candidate":
		blockers = append(blockers, "live_certification_required")
	case "custom_template":
		blockers = append(blockers, "custom_template")
	default:
		blockers = append(blockers, "entrypoint_strategy_missing")
	}

	if len(blockers) > 0 {
		readiness.IsConfigured = false
		readiness.ProbeState = "blocked"
		readiness.PrimaryBlocker = blockers[0]
		readiness.Blockers = dedupeStrings(blockers)
		readiness.StatusMessage = passiveBlockedStatus(readiness.PrimaryBlocker)
		return readiness
	}

	readiness.IsConfigured = true
	return readiness
}

func (r *Runner) commandExists(command string) bool {
	lookPath := r.lookPathFunc
	if lookPath == nil {
		lookPath = exec.LookPath
	}
	_, err := lookPath(command)
	return err == nil
}

func passiveCredentialState(entry config.RegisteredAgent) string {
	switch strings.TrimSpace(entry.CredentialPolicy) {
	case "delegated_to_adapter":
		return "delegated"
	case "none":
		return "ready"
	case "env_var":
		if strings.TrimSpace(entry.RequiresAPIKey) == "" {
			return "unknown"
		}
		if strings.TrimSpace(os.Getenv(entry.RequiresAPIKey)) == "" {
			return "missing"
		}
		return "ready"
	default:
		if strings.TrimSpace(entry.RequiresAPIKey) != "" {
			if strings.TrimSpace(os.Getenv(entry.RequiresAPIKey)) == "" {
				return "missing"
			}
			return "ready"
		}
		return "unknown"
	}
}

func isMutableAdapterInvocation(command string, args []string) bool {
	if command != "npx" {
		return false
	}
	for _, arg := range args {
		if strings.Contains(arg, "@latest") {
			return true
		}
	}
	return false
}

func dedupeStrings(values []string) []string {
	seen := map[string]bool{}
	result := make([]string, 0, len(values))
	for _, value := range values {
		if value == "" || seen[value] {
			continue
		}
		seen[value] = true
		result = append(result, value)
	}
	return result
}

func passiveBlockedStatus(blocker string) string {
	switch blocker {
	case "adapter_missing":
		return "Configured ACP adapter command is not available on PATH."
	case "agent_binary_missing":
		return "Downstream agent CLI controlled by the adapter is not available on PATH."
	case "binary_missing":
		return "Configured ACP entrypoint command is not available on PATH."
	case "credentials_missing":
		return "Required API key or credential environment variable is missing."
	case "mutable_adapter_invocation":
		return "Configured ACP adapter invocation uses a mutable package version."
	case "custom_template":
		return "Create a distinct named custom ACP profile instead of certifying the seeded custom template; record command, args, env, workspace policy, and evidence bundle."
	case "live_certification_required":
		return "Run live ACP certification before claiming this agent is supported."
	case "entrypoint_strategy_missing":
		return "Identify and configure a concrete ACP stdio entrypoint before live certification."
	default:
		return "ACP entrypoint readiness is blocked until setup is complete."
	}
}

func defaultAgentCapabilities() map[string]interface{} {
	return map[string]interface{}{
		"loadSession": false,
		"promptCapabilities": map[string]bool{
			"image":           false,
			"audio":           false,
			"embeddedContext": false,
		},
		"mcpCapabilities": map[string]bool{
			"http": false,
			"sse":  false,
		},
		"sessionCapabilities": map[string]interface{}{},
	}
}

func (r *Runner) getCachedCapabilities() map[string]interface{} {
	r.capsMu.Lock()
	defer r.capsMu.Unlock()
	if r.cachedCaps == nil {
		return nil
	}
	return copyMap(r.cachedCaps)
}

func (r *Runner) updateCachedCapabilities(raw json.RawMessage) {
	caps := parseAgentCapabilities(raw)
	if caps == nil {
		return
	}
	r.setCachedCapabilities(caps)
}

func (r *Runner) setCachedCapabilities(caps map[string]interface{}) {
	r.capsMu.Lock()
	r.cachedCaps = copyMap(caps)
	r.capsMu.Unlock()
}

func validateSessionNewMCPTransports(raw json.RawMessage, caps map[string]interface{}) error {
	if raw == nil {
		return nil
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal(raw, &params); err != nil {
		return fmt.Errorf("invalid session/new params")
	}
	rawServers, ok := params["mcpServers"]
	if !ok || len(rawServers) == 0 || string(rawServers) == "null" {
		return nil
	}
	var servers []map[string]interface{}
	if err := json.Unmarshal(rawServers, &servers); err != nil {
		return fmt.Errorf("mcpServers must be an array")
	}
	for idx, server := range servers {
		rawTransport, ok := server["type"]
		if !ok {
			return fmt.Errorf("mcpServers[%d].type must be a string", idx)
		}
		transport, ok := rawTransport.(string)
		if !ok {
			return fmt.Errorf("mcpServers[%d].type must be a string", idx)
		}
		normalizedTransport := strings.ToLower(strings.TrimSpace(transport))
		if normalizedTransport == "" {
			return fmt.Errorf("mcpServers[%d].type must not be empty", idx)
		}
		switch normalizedTransport {
		case "stdio", "websocket":
			continue
		case "http":
			if !capabilityEnabled(caps, "mcpCapabilities", "http") {
				return fmt.Errorf("mcpServers transport http requires agentCapabilities.mcpCapabilities.http")
			}
		case "sse":
			if !capabilityEnabled(caps, "mcpCapabilities", "sse") {
				return fmt.Errorf("mcpServers transport sse requires agentCapabilities.mcpCapabilities.sse")
			}
		default:
			return fmt.Errorf("mcpServers[%d].type %q is not supported", idx, transport)
		}
	}
	return nil
}

func capabilityEnabled(caps map[string]interface{}, section string, capability string) bool {
	if caps == nil {
		return false
	}
	rawSection, ok := caps[section]
	if !ok {
		return false
	}
	switch typedSection := rawSection.(type) {
	case map[string]interface{}:
		rawValue, ok := typedSection[capability]
		if !ok {
			return false
		}
		return capabilityValueEnabled(rawValue)
	case map[string]bool:
		return typedSection[capability]
	case map[string]map[string]interface{}:
		_, ok := typedSection[capability]
		return ok
	default:
		return false
	}
}

func capabilityValueEnabled(value interface{}) bool {
	switch typedValue := value.(type) {
	case bool:
		return typedValue
	case nil:
		return false
	default:
		return true
	}
}

func (r *Runner) refreshCapabilities() map[string]interface{} {
	agentEntry, err := r.resolveAgentEntry("")
	if err != nil {
		return nil
	}
	agentCfg, err := resolveLaunchAgentConfig(agentEntry)
	if err != nil {
		return nil
	}
	caps := r.probeAgentCapabilities(agentCfg, 5*time.Second)
	if caps == nil {
		return nil
	}
	r.capsMu.Lock()
	r.cachedCaps = caps
	r.capsMu.Unlock()
	return copyMap(caps)
}

func (r *Runner) isAgentReady(entry config.RegisteredAgent) bool {
	return r.passiveAgentReadiness(entry).IsConfigured
}

func expandAgentEnv(values []string) []string {
	if len(values) == 0 {
		return values
	}
	expanded := make([]string, len(values))
	for i, value := range values {
		key, rawValue, ok := strings.Cut(value, "=")
		if !ok {
			expanded[i] = value
			continue
		}
		expanded[i] = key + "=" + expandBracedEnvValue(rawValue)
	}
	return expanded
}

func expandBracedEnvValue(value string) string {
	return envPlaceholderPattern.ReplaceAllStringFunc(value, func(match string) string {
		name := strings.TrimSuffix(strings.TrimPrefix(match, "${"), "}")
		return os.Getenv(name)
	})
}

func (r *Runner) probeAgentCapabilities(agentCfg config.AgentConfig, timeout time.Duration) map[string]interface{} {
	downstream, cmd, err := r.spawnFunc(agentCfg)
	if err != nil {
		return nil
	}
	runErr := make(chan error, 1)
	go func() {
		runErr <- downstream.Run()
	}()

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	initParams := map[string]interface{}{
		"protocolVersion": defaultProtocolVersion,
		"clientCapabilities": map[string]interface{}{
			"fs": map[string]bool{
				"readTextFile":  true,
				"writeTextFile": true,
			},
			"terminal": r.cfg.Execution.Enabled,
		},
		"clientInfo": map[string]string{
			"name":    runnerName,
			"title":   "TLDW ACP Runner",
			"version": runnerVersion,
		},
	}

	resp, err := downstream.Call(ctx, "initialize", initParams)
	r.terminateProcess(cmd)
	select {
	case <-runErr:
	default:
	}
	if err != nil || resp == nil || resp.Error != nil {
		return nil
	}

	return parseAgentCapabilities(resp.Result)
}

func parseAgentCapabilities(raw json.RawMessage) map[string]interface{} {
	if raw == nil {
		return nil
	}
	var payload map[string]interface{}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil
	}
	caps, ok := payload["agentCapabilities"].(map[string]interface{})
	if !ok {
		return nil
	}
	if _, ok := caps["mcpCapabilities"]; !ok {
		if legacy, ok := caps["mcp"].(map[string]interface{}); ok {
			caps["mcpCapabilities"] = legacy
		}
	}
	return caps
}

func copyMap(src map[string]interface{}) map[string]interface{} {
	dst := make(map[string]interface{}, len(src))
	for key, value := range src {
		dst[key] = value
	}
	return dst
}

// Keep the session discoverable until teardown completes. Concurrent close,
// downstream EOF and shutdown all wait for the same cleanup.
func (r *Runner) cleanupSession(session *Session) {
	if session == nil {
		return
	}
	session.cleanupOnce.Do(func() {
		session.promptMu.Lock()
		session.closed = true
		operation := session.activePrompt
		if operation != nil {
			operation.cancel()
		}
		session.promptMu.Unlock()
		if session.terminal != nil {
			session.terminal.Close()
		}
		r.terminateProcess(session.process)
		session.downstream.markClosed(ErrConnectionClosed)
		if operation != nil {
			<-operation.done
		}
		r.sessionsMu.Lock()
		if r.sessions[session.id] == session {
			delete(r.sessions, session.id)
		}
		r.sessionsMu.Unlock()
	})
}

func (r *Runner) terminateProcess(cmd *exec.Cmd) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	_ = cmd.Process.Kill()
	_, _ = cmd.Process.Wait()
}

func (r *Runner) shutdown() {
	if r.upstream != nil {
		r.upstream.markClosed(ErrConnectionClosed)
	}
	r.sessionsMu.Lock()
	r.shuttingDown = true
	sessions := make([]*Session, 0, len(r.sessions))
	for _, session := range r.sessions {
		sessions = append(sessions, session)
	}
	r.sessionsMu.Unlock()
	for _, session := range sessions {
		r.cleanupSession(session)
	}
	r.bootstrapWg.Wait()
}

func (r *Runner) handleDownstreamNotification(session *Session, msg *RPCMessage) {
	if r.upstream == nil || (r.promptOnly && msg.Method != "session/update") {
		return
	}
	if msg.Method == "session/update" {
		var params map[string]json.RawMessage
		var sessionID string
		if session == nil || json.Unmarshal(msg.Params, &params) != nil || json.Unmarshal(params["sessionId"], &sessionID) != nil || sessionID == "" || r.getSession(sessionID) != session {
			return
		}
		var update map[string]json.RawMessage
		_ = json.Unmarshal(params["update"], &update)
		rawKind := update["sessionUpdate"]
		var kind interface{}
		useFallback := len(rawKind) == 0
		if json.Unmarshal(rawKind, &kind) == nil {
			// Match the server's exact nested-kind or outer-type classifier.
			switch value := kind.(type) {
			case nil:
				useFallback = true
			case string:
				useFallback = value == ""
			case bool:
				useFallback = !value
			case float64:
				useFallback = value == 0
			case []interface{}:
				useFallback = len(value) == 0
			case map[string]interface{}:
				useFallback = len(value) == 0
			}
		}
		if useFallback {
			_ = json.Unmarshal(params["type"], &kind)
		}
		kindText, _ := kind.(string)
		if kindText == "agent_message_chunk" {
			session.promptMu.Lock()
			operation := session.activePrompt
			// Preserve raw no-prompt notifications; the server owns admission.
			// A known prompt must stop relay at its actual downstream reply.
			allowed := !session.closed && (operation == nil || (!operation.nativeRelayClosed && operation.ctx.Err() == nil))
			session.promptMu.Unlock()
			if !allowed {
				return
			}
		}
	}
	_ = r.upstream.SendMessage(msg)
}

func (r *Runner) handleDownstreamRequest(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	if r.promptOnly {
		if msg.Method == "session/request_permission" {
			return NewResultResponse(msg.ID, json.RawMessage(`{"outcome":{"outcome":"cancelled"}}`)), nil
		}
		return NewErrorResponse(msg.ID, ErrInvalidReq, "downstream requests are disabled in prompt-only mode"), nil
	}
	if strings.HasPrefix(msg.Method, "terminal/") {
		// The downstream request handler is live during initialize and session/new.
		// A terminal needs an owner that shutdown can find.
		r.sessionsMu.Lock()
		registered := !r.shuttingDown && session.id != "" && r.sessions[session.id] == session
		r.sessionsMu.Unlock()
		if !registered {
			return NewErrorResponse(msg.ID, ErrInvalidReq, "terminal session is not active"), nil
		}
	}
	switch msg.Method {
	case "fs/read_text_file":
		return r.handleFSRead(session, msg)
	case "fs/write_text_file":
		return r.handleFSWrite(session, msg)
	case "search/grep":
		return r.handleSearchGrep(session, msg)
	case "search/glob":
		return r.handleSearchGlob(session, msg)
	case "git/status":
		return r.handleGitStatus(session, msg)
	case "git/diff":
		return r.handleGitDiff(session, msg)
	case "git/log":
		return r.handleGitLog(session, msg)
	case "git/branch":
		return r.handleGitBranch(session, msg)
	case "terminal/create":
		return r.handleTerminalCreate(session, msg)
	case "terminal/output":
		return r.handleTerminalOutput(session, msg)
	case "terminal/wait_for_exit":
		return r.handleTerminalWait(session, msg)
	case "terminal/kill":
		return r.handleTerminalKill(session, msg)
	case "terminal/release":
		return r.handleTerminalRelease(session, msg)
	case "session/request_permission":
		return r.handlePermissionRequest(session, msg)
	case "session/ask_user":
		return r.handleAskUserRequest(session, msg)
	default:
		return NewErrorResponse(msg.ID, ErrMethodNotFound, "method not found"), nil
	}
}

func (r *Runner) handleAskUserRequest(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	if r.upstream == nil {
		return NewResultResponse(msg.ID, map[string]interface{}{"outcome": "cancelled"}), nil
	}
	var params map[string]json.RawMessage
	var sessionID string
	if session == nil || json.Unmarshal(msg.Params, &params) != nil || json.Unmarshal(params["sessionId"], &sessionID) != nil || sessionID == "" || r.getSession(sessionID) != session {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid session/ask_user sessionId"), nil
	}
	var ctx context.Context
	var cancel context.CancelFunc
	if operation := session.currentPrompt(); operation != nil {
		ctx = operation.ctx
	} else {
		ctx, cancel = context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
	}
	resp, err := r.upstream.CallRaw(ctx, "session/ask_user", msg.Params)
	if err != nil || resp == nil || resp.Error != nil {
		return NewResultResponse(msg.ID, map[string]interface{}{"outcome": "cancelled"}), nil
	}
	return NewResultResponse(msg.ID, json.RawMessage(resp.Result)), nil
}

func (r *Runner) handlePermissionRequest(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	if r.upstream == nil {
		fallback := map[string]interface{}{
			"outcome": map[string]interface{}{"outcome": "cancelled"},
		}
		return NewResultResponse(msg.ID, fallback), nil
	}

	var params map[string]json.RawMessage
	var sessionID string
	if session == nil || json.Unmarshal(msg.Params, &params) != nil || json.Unmarshal(params["sessionId"], &sessionID) != nil || sessionID == "" || r.getSession(sessionID) != session {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid session/request_permission sessionId"), nil
	}

	var ctx context.Context
	var cancel context.CancelFunc
	if operation := session.currentPrompt(); operation != nil {
		ctx = operation.ctx
	} else {
		ctx, cancel = context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
	}
	resp, err := r.upstream.CallRaw(ctx, "session/request_permission", msg.Params)
	if err != nil || resp == nil {
		fallback := map[string]interface{}{
			"outcome": map[string]interface{}{"outcome": "cancelled"},
		}
		return NewResultResponse(msg.ID, fallback), nil
	}
	if resp.Error != nil {
		return NewResultResponse(msg.ID, map[string]interface{}{
			"outcome": map[string]interface{}{"outcome": "cancelled"},
		}), nil
	}

	return NewResultResponse(msg.ID, json.RawMessage(resp.Result)), nil
}

func (r *Runner) approveDirectTool(session *Session, msg *RPCMessage, input map[string]interface{}) bool {
	if session.id == "" {
		return false
	}
	params, err := json.Marshal(map[string]interface{}{
		"sessionId": session.id,
		"tool":      map[string]interface{}{"name": msg.Method, "input": input},
	})
	if err != nil {
		return false
	}
	response, err := r.handlePermissionRequest(session, &RPCMessage{ID: msg.ID, Method: "session/request_permission", Params: params})
	if err != nil || response == nil || response.Error != nil {
		return false
	}
	raw, err := json.Marshal(response.Result)
	if err != nil {
		return false
	}
	var result struct {
		Outcome struct {
			Outcome string `json:"outcome"`
		} `json:"outcome"`
	}
	if err := json.Unmarshal(raw, &result); err != nil {
		return false
	}
	return result.Outcome.Outcome == "approved"
}

func (r *Runner) handleFSRead(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID string `json:"sessionId"`
		Path      string `json:"path"`
		Line      int    `json:"line"`
		Limit     int    `json:"limit"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid fs/read_text_file params"), nil
	}
	if params.Path == "" || !filepath.IsAbs(params.Path) {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "path must be absolute"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	args := map[string]interface{}{"path": params.Path}
	if params.Limit > 0 {
		startLine := params.Line
		if startLine <= 0 {
			startLine = 1
		}
		args["start_line"] = startLine
		args["end_line"] = startLine + params.Limit - 1
	} else if params.Line > 0 {
		args["start_line"] = params.Line
	}

	res, err := session.fsTools.Read(args)
	if err != nil || !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, "failed to read file"), nil
	}

	data, ok := res.Data.(map[string]interface{})
	if !ok {
		return NewErrorResponse(msg.ID, ErrInternal, "unexpected read result"), nil
	}
	content, _ := data["content"].(string)
	return NewResultResponse(msg.ID, map[string]interface{}{"content": content}), nil
}

func (r *Runner) handleFSWrite(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID string `json:"sessionId"`
		Path      string `json:"path"`
		Content   string `json:"content"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid fs/write_text_file params"), nil
	}
	if params.Path == "" || !filepath.IsAbs(params.Path) {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "path must be absolute"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	args := map[string]interface{}{"path": params.Path, "content": params.Content}
	if _, err := session.workspace.ResolvePath(params.Path); err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, "failed to write file"), nil
	}
	operation := session.currentPrompt()
	if r.cfg.Security.RequireApprovalForWrites && !r.approveDirectTool(session, msg, args) {
		return NewErrorResponse(msg.ID, ErrInvalidReq, "file write permission not approved"), nil
	}
	return session.runDirectTool(operation, msg.ID, func() (*RPCResponse, error) {
		res, err := session.fsTools.Write(args)
		if err != nil || !res.OK {
			return NewErrorResponse(msg.ID, ErrInternal, "failed to write file"), nil
		}
		return NewResultResponse(msg.ID, nil), nil
	})
}

func (r *Runner) handleSearchGrep(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	params, err := parseParams(msg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid search/grep params"), nil
	}
	if err := validateSessionID(params, session.id); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	delete(params, "sessionId")

	res, err := session.searchTools.Grep(params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	if !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, res.Error), nil
	}
	return NewResultResponse(msg.ID, res.Data), nil
}

func (r *Runner) handleSearchGlob(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	params, err := parseParams(msg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid search/glob params"), nil
	}
	if err := validateSessionID(params, session.id); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	delete(params, "sessionId")

	res, err := session.searchTools.Glob(params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	if !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, res.Error), nil
	}
	return NewResultResponse(msg.ID, res.Data), nil
}

func (r *Runner) handleGitStatus(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	params, err := parseParams(msg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid git/status params"), nil
	}
	if err := validateSessionID(params, session.id); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	delete(params, "sessionId")

	res, err := session.gitTools.Status(params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	if !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, res.Error), nil
	}
	return NewResultResponse(msg.ID, res.Data), nil
}

func (r *Runner) handleGitDiff(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	params, err := parseParams(msg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid git/diff params"), nil
	}
	if err := validateSessionID(params, session.id); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	delete(params, "sessionId")

	res, err := session.gitTools.Diff(params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	if !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, res.Error), nil
	}
	return NewResultResponse(msg.ID, res.Data), nil
}

func (r *Runner) handleGitLog(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	params, err := parseParams(msg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid git/log params"), nil
	}
	if err := validateSessionID(params, session.id); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	delete(params, "sessionId")

	res, err := session.gitTools.Log(params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	if !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, res.Error), nil
	}
	return NewResultResponse(msg.ID, res.Data), nil
}

func (r *Runner) handleGitBranch(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	params, err := parseParams(msg)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid git/branch params"), nil
	}
	if err := validateSessionID(params, session.id); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, err.Error()), nil
	}
	delete(params, "sessionId")

	res, err := session.gitTools.Branch(params)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	if !res.OK {
		return NewErrorResponse(msg.ID, ErrInternal, res.Error), nil
	}
	return NewResultResponse(msg.ID, res.Data), nil
}

func (r *Runner) handleTerminalCreate(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID       string   `json:"sessionId"`
		Command         string   `json:"command"`
		Args            []string `json:"args"`
		Cwd             string   `json:"cwd"`
		OutputByteLimit int      `json:"outputByteLimit"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid terminal/create params"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	input := map[string]interface{}{"command": params.Command, "args": params.Args, "cwd": params.Cwd, "outputByteLimit": params.OutputByteLimit}
	operation := session.currentPrompt()
	if r.cfg.Security.RequireApprovalForExec && !r.approveDirectTool(session, msg, input) {
		return NewErrorResponse(msg.ID, ErrInvalidReq, "terminal permission not approved"), nil
	}
	return session.runDirectTool(operation, msg.ID, func() (*RPCResponse, error) {
		termID, err := session.terminal.Create(params.Command, params.Args, params.Cwd, params.OutputByteLimit)
		if err != nil {
			return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
		}
		return NewResultResponse(msg.ID, map[string]string{"terminalId": termID}), nil
	})
}

func (r *Runner) handleTerminalOutput(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID  string `json:"sessionId"`
		TerminalID string `json:"terminalId"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid terminal/output params"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	output, truncated, exitStatus, err := session.terminal.Output(params.TerminalID)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}

	result := map[string]interface{}{
		"output":    output,
		"truncated": truncated,
	}
	if exitStatus != nil {
		result["exitStatus"] = exitStatus
	}

	return NewResultResponse(msg.ID, result), nil
}

func (r *Runner) handleTerminalWait(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID  string `json:"sessionId"`
		TerminalID string `json:"terminalId"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid terminal/wait_for_exit params"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	waitCtx := context.Background()
	if operation := session.currentPrompt(); operation != nil {
		waitCtx = operation.ctx
	}
	status, err := session.terminal.WaitForExitContext(waitCtx, params.TerminalID)
	if err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}

	return NewResultResponse(msg.ID, map[string]interface{}{
		"exitCode": status.ExitCode,
		"signal":   status.Signal,
	}), nil
}

func (r *Runner) handleTerminalKill(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID  string `json:"sessionId"`
		TerminalID string `json:"terminalId"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid terminal/kill params"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	if err := session.terminal.Kill(params.TerminalID); err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	return NewResultResponse(msg.ID, nil), nil
}

func (r *Runner) handleTerminalRelease(session *Session, msg *RPCMessage) (*RPCResponse, error) {
	var params struct {
		SessionID  string `json:"sessionId"`
		TerminalID string `json:"terminalId"`
	}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "invalid terminal/release params"), nil
	}
	if params.SessionID != "" && session.id != params.SessionID {
		return NewErrorResponse(msg.ID, ErrInvalidParams, "sessionId mismatch"), nil
	}

	if err := session.terminal.Release(params.TerminalID); err != nil {
		return NewErrorResponse(msg.ID, ErrInternal, err.Error()), nil
	}
	return NewResultResponse(msg.ID, nil), nil
}

func parseParams(msg *RPCMessage) (map[string]interface{}, error) {
	if msg.Params == nil {
		return map[string]interface{}{}, nil
	}
	var params map[string]interface{}
	if err := json.Unmarshal(msg.Params, &params); err != nil {
		return nil, err
	}
	return params, nil
}

func validateSessionID(params map[string]interface{}, sessionID string) error {
	if params == nil {
		return nil
	}
	raw, ok := params["sessionId"]
	if !ok {
		return nil
	}
	value, ok := raw.(string)
	if !ok || value == "" {
		return nil
	}
	if value != sessionID {
		return fmt.Errorf("sessionId mismatch")
	}
	return nil
}

func (r *Runner) getSession(id string) *Session {
	r.sessionsMu.Lock()
	defer r.sessionsMu.Unlock()
	return r.sessions[id]
}

func (r *Runner) spawnDownstream(agent config.AgentConfig) (*Conn, *exec.Cmd, error) {
	cmd := exec.Command(agent.Command, agent.Args...)
	cmd.Env = append(os.Environ(), agent.Env...)
	cmd.Stderr = os.Stderr

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, nil, fmt.Errorf("downstream stdin: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, fmt.Errorf("downstream stdout: %w", err)
	}

	if err := cmd.Start(); err != nil {
		return nil, nil, fmt.Errorf("start downstream: %w", err)
	}

	return NewConn(stdout, stdin), cmd, nil
}
