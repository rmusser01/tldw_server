package acp

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/mcp/tools"
	"github.com/tldw/tldw-agent/internal/workspace"
)

type TerminalManager struct {
	config    *config.Config
	session   *workspace.Session
	commands  []tools.Command
	ctx       context.Context
	cancel    context.CancelFunc
	mu        sync.Mutex
	terminals map[string]*terminalProcess
	nextID    int64
}

type terminalProcess struct {
	id       string
	cmd      *exec.Cmd
	cancel   context.CancelFunc
	output   *cappedBuffer
	done     chan struct{}
	exitCode *int
	signal   *string
}

type cappedBuffer struct {
	mu        sync.Mutex
	buf       []byte
	limit     int
	head      int // Index of the oldest byte once the buffer fills.
	truncated bool
}

func (b *cappedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	n := len(p)
	if n >= b.limit {
		b.truncated = b.truncated || len(b.buf) > 0 || n > b.limit
		b.buf = append(b.buf[:0], p[n-b.limit:]...)
		b.head = 0
		return n, nil
	}

	// Grow on demand until the cap, then overwrite just the displaced bytes.
	fill := min(n, b.limit-len(b.buf))
	b.buf = append(b.buf, p[:fill]...)
	p = p[fill:]
	if len(p) > 0 {
		b.truncated = true
		written := copy(b.buf[b.head:], p)
		copy(b.buf, p[written:])
		b.head = (b.head + len(p)) % b.limit
	}
	return n, nil
}

func (b *cappedBuffer) Snapshot() (string, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	var tail strings.Builder
	tail.Grow(len(b.buf))
	tail.Write(b.buf[b.head:])
	tail.Write(b.buf[:b.head])
	// Decode after joining both segments. A rune can straddle the wrap point.
	return strings.ToValidUTF8(tail.String(), ""), b.truncated
}

func NewTerminalManager(cfg *config.Config, session *workspace.Session) *TerminalManager {
	commands := append([]tools.Command{}, tools.DefaultCommands()...)
	commands = append(commands, cfg.Execution.CustomCommands...)

	ctx, cancel := context.WithCancel(context.Background())
	return &TerminalManager{
		ctx:       ctx,
		cancel:    cancel,
		config:    cfg,
		session:   session,
		commands:  commands,
		terminals: make(map[string]*terminalProcess),
	}
}

func (m *TerminalManager) Create(command string, args []string, cwd string, outputLimit int) (string, error) {
	if !m.config.Execution.Enabled {
		return "", fmt.Errorf("terminal execution disabled")
	}

	cmdDef, extraArgs, err := m.matchAllowlist(command, args)
	if err != nil {
		return "", err
	}
	for _, arg := range extraArgs {
		if containsShellMeta(arg) {
			return "", fmt.Errorf("argument %q contains disallowed characters", arg)
		}
	}

	fullCmd := cmdDef.Template
	if len(extraArgs) > 0 {
		fullCmd = fullCmd + " " + strings.Join(extraArgs, " ")
	}

	if cwd == "" {
		cwd = m.session.Root()
	}
	if cwd == "" {
		return "", fmt.Errorf("workspace root not set")
	}
	if !isAbsPath(cwd) {
		return "", fmt.Errorf("cwd must be absolute")
	}
	absCwd, err := m.session.ResolvePath(cwd)
	if err != nil {
		return "", fmt.Errorf("invalid cwd: %w", err)
	}

	limit := m.config.Execution.MaxOutputBytes
	if limit <= 0 {
		limit = 1024 * 1024
	}
	if outputLimit > 0 && outputLimit < limit {
		limit = outputLimit
	}

	// A concurrent Close either prevents the start or joins the registered child.
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.ctx.Err() != nil {
		return "", fmt.Errorf("terminal manager closed")
	}

	ctx, cancel := context.WithCancel(m.ctx)
	cmd := buildShellCommand(ctx, m.config.Execution.Shell, fullCmd)
	cmd.Dir = absCwd
	cmd.Env = append(os.Environ(), cmdDef.Env...)
	configureTerminalProcess(cmd)

	// os/exec owns the output pipe and joins the copier in Wait. Bound the
	// drain if a detached descendant holds an inherited descriptor open.
	buffer := &cappedBuffer{limit: limit}
	cmd.Stdout, cmd.Stderr = buffer, buffer
	cmd.WaitDelay = 2 * time.Second
	if err := cmd.Start(); err != nil {
		cancel()
		return "", fmt.Errorf("start command: %w", err)
	}

	m.nextID++
	termID := fmt.Sprintf("term_%d", m.nextID)
	proc := &terminalProcess{
		id:     termID,
		cmd:    cmd,
		cancel: cancel,
		output: buffer,
		done:   make(chan struct{}),
	}
	m.terminals[termID] = proc
	go proc.wait()
	return termID, nil
}

func (p *terminalProcess) wait() {
	defer close(p.done)
	defer p.cancel()
	// Non-zero exits are normal terminal results, including signal exits.
	_ = p.cmd.Wait()
	state := p.cmd.ProcessState
	if state == nil {
		return
	}
	code := state.ExitCode()
	p.exitCode = &code
	if status, ok := state.Sys().(syscall.WaitStatus); ok && status.Signaled() {
		signal := status.Signal().String()
		p.signal = &signal
	}
}

// Close cancels every terminal in this session and joins all output copying.
// The child waiters do not acquire m.mu, so concurrent callers join the same teardown.
func (m *TerminalManager) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cancel()
	for id, proc := range m.terminals {
		<-proc.done
		delete(m.terminals, id)
	}
}

func (m *TerminalManager) Output(terminalID string) (string, bool, *TerminalExitStatus, error) {
	proc := m.get(terminalID)
	if proc == nil {
		return "", false, nil, fmt.Errorf("terminal not found")
	}

	var exitStatus *TerminalExitStatus
	select {
	case <-proc.done:
		exitStatus = &TerminalExitStatus{ExitCode: proc.exitCode, Signal: proc.signal}
	default:
	}

	// A reported exit must always include the final output bytes.
	data, truncated := proc.output.Snapshot()
	return data, truncated, exitStatus, nil
}

func (m *TerminalManager) WaitForExit(terminalID string) (*TerminalExitStatus, error) {
	return m.WaitForExitContext(context.Background(), terminalID)
}

func (m *TerminalManager) WaitForExitContext(ctx context.Context, terminalID string) (*TerminalExitStatus, error) {
	proc := m.get(terminalID)
	if proc == nil {
		return nil, fmt.Errorf("terminal not found")
	}

	select {
	case <-proc.done:
		return &TerminalExitStatus{ExitCode: proc.exitCode, Signal: proc.signal}, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (m *TerminalManager) Kill(terminalID string) error {
	proc := m.get(terminalID)
	if proc == nil {
		return fmt.Errorf("terminal not found")
	}

	proc.cancel()
	return nil
}

func (m *TerminalManager) Release(terminalID string) error {
	proc := m.get(terminalID)
	if proc == nil {
		return nil
	}
	proc.cancel()
	<-proc.done

	m.mu.Lock()
	delete(m.terminals, terminalID)
	m.mu.Unlock()
	return nil
}

func (m *TerminalManager) get(terminalID string) *terminalProcess {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.terminals[terminalID]
}

func (m *TerminalManager) matchAllowlist(command string, args []string) (tools.Command, []string, error) {
	requested := append([]string{command}, args...)
	for _, cmd := range m.commands {
		templateTokens := strings.Fields(cmd.Template)
		if len(templateTokens) == 0 {
			continue
		}
		if len(requested) < len(templateTokens) {
			continue
		}
		if !tokensMatchPrefix(templateTokens, requested) {
			continue
		}

		extra := requested[len(templateTokens):]
		if len(extra) > 0 {
			if !cmd.AllowArgs {
				continue
			}
			if cmd.MaxArgs > 0 && len(extra) > cmd.MaxArgs {
				continue
			}
		}
		return cmd, extra, nil
	}
	return tools.Command{}, nil, fmt.Errorf("command not in allowlist")
}

func tokensMatchPrefix(prefix []string, full []string) bool {
	if len(prefix) > len(full) {
		return false
	}
	for i := range prefix {
		if prefix[i] != full[i] {
			return false
		}
	}
	return true
}

func buildShellCommand(ctx context.Context, shell, command string) *exec.Cmd {
	if runtime.GOOS == "windows" {
		if shell == "auto" || shell == "" {
			shell = "powershell"
		}
		switch shell {
		case "powershell":
			return exec.CommandContext(ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command", command)
		case "cmd":
			return exec.CommandContext(ctx, "cmd", "/c", command)
		default:
			return exec.CommandContext(ctx, shell, "-c", command)
		}
	}

	if shell == "auto" || shell == "" {
		shell = "sh"
	}
	return exec.CommandContext(ctx, shell, "-c", command)
}

func containsShellMeta(s string) bool {
	metaChars := []string{
		";", "&", "|", "`", "$", "(", ")", "{", "}", "<", ">",
		"'", "\"", "\\", "\n", "\r",
	}

	for _, meta := range metaChars {
		if strings.Contains(s, meta) {
			return true
		}
	}

	return false
}

func isAbsPath(path string) bool {
	if runtime.GOOS == "windows" {
		return strings.HasPrefix(path, "\\\\") || (len(path) > 1 && path[1] == ':')
	}
	return strings.HasPrefix(path, "/")
}

// TerminalExitStatus mirrors ACP exit status structure.
type TerminalExitStatus struct {
	ExitCode *int    `json:"exitCode"`
	Signal   *string `json:"signal"`
}
