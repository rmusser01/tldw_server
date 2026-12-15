package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
)

type RequestHandler func(msg *RPCMessage) (*RPCResponse, error)
type NotificationHandler func(msg *RPCMessage)

var ErrConnectionClosed = errors.New("acp connection closed")

const defaultMaxConcurrentRequests = 64

// Conn manages JSON-RPC communication over ACP stdio framing.
type Conn struct {
	reader *bufio.Reader
	writer io.Writer

	writeMu sync.Mutex

	pending           map[string]chan *RPCMessage
	responseObservers map[string]func()
	pendingMu         sync.Mutex
	nextID            int64
	closeErr          atomic.Value
	closeOnce         sync.Once
	closed            chan struct{}

	handlerMu    sync.RWMutex
	handler      RequestHandler
	notification NotificationHandler
	reqSem       chan struct{}
	cancelSem    chan struct{}
}

// NewConn creates a new ACP connection.
func NewConn(r io.Reader, w io.Writer) *Conn {
	return &Conn{
		reader:            bufio.NewReader(r),
		writer:            w,
		pending:           make(map[string]chan *RPCMessage),
		responseObservers: make(map[string]func()),
		closed:            make(chan struct{}),
		reqSem:            make(chan struct{}, defaultMaxConcurrentRequests),
		cancelSem:         make(chan struct{}, 8),
	}
}

// SetMaxConcurrentRequests bounds concurrent in-flight request handlers on this connection.
func (c *Conn) SetMaxConcurrentRequests(limit int) {
	if limit < 1 {
		limit = 1
	}
	c.handlerMu.Lock()
	c.reqSem = make(chan struct{}, limit)
	c.handlerMu.Unlock()
}

// SetHandler registers a request handler.
func (c *Conn) SetHandler(handler RequestHandler) {
	c.handlerMu.Lock()
	c.handler = handler
	c.handlerMu.Unlock()
}

// SetNotificationHandler registers a notification handler.
func (c *Conn) SetNotificationHandler(handler NotificationHandler) {
	c.handlerMu.Lock()
	c.notification = handler
	c.handlerMu.Unlock()
}

// Run starts the read loop and blocks until EOF or error.
func (c *Conn) Run() error {
	for {
		payload, err := ReadLineMessage(c.reader)
		if err != nil {
			if err == io.EOF {
				c.markClosed(io.EOF)
				return nil
			}
			c.markClosed(err)
			return err
		}

		var msg RPCMessage
		if err := json.Unmarshal(payload, &msg); err != nil {
			unmarshalErr := fmt.Errorf("unmarshal message: %w", err)
			c.markClosed(unmarshalErr)
			return unmarshalErr
		}

		if msg.Method != "" {
			if len(msg.ID) == 0 || string(msg.ID) == "null" {
				c.handlerMu.RLock()
				notify := c.notification
				c.handlerMu.RUnlock()
				if notify != nil {
					notify(&msg)
				}
				continue
			}

			// Dispatch cancellation onto its own bounded reserved lane so overload
			// never blocks Stop AND a slow downstream writer never stalls the reader loop.
			if msg.Method == "session/cancel" {
				msgCopy := msg
				select {
				case c.cancelSem <- struct{}{}:
					go func(req RPCMessage) {
						defer func() { <-c.cancelSem }()
						resp, err := c.handleRequest(&req)
						if err != nil {
							resp = NewErrorResponse(req.ID, ErrInternal, err.Error())
						}
						if resp != nil {
							if err := c.SendResponse(resp); err != nil {
								c.markClosed(err)
							}
						}
					}(msgCopy)
				default:
					overloadResp := NewErrorResponse(msg.ID, ErrOverloaded, "cancel queue overloaded")
					if err := c.SendResponse(overloadResp); err != nil {
						c.markClosed(err)
						return err
					}
				}
				continue
			}

			c.handlerMu.RLock()
			sem := c.reqSem
			c.handlerMu.RUnlock()
			select {
			case sem <- struct{}{}:
				msgCopy := msg
				go func(req RPCMessage, slot chan struct{}) {
					defer func() { <-slot }()
					resp, err := c.handleRequest(&req)
					if err != nil {
						resp = NewErrorResponse(req.ID, ErrInternal, err.Error())
					}
					if resp != nil {
						if err := c.SendResponse(resp); err != nil {
							c.markClosed(err)
						}
					}
				}(msgCopy, sem)
			default:
				overloadResp := NewErrorResponse(msg.ID, ErrOverloaded, "runner overloaded")
				if err := c.SendResponse(overloadResp); err != nil {
					c.markClosed(err)
					return err
				}
			}
			continue
		}

		if len(msg.ID) > 0 {
			c.deliverResponse(&msg)
		}
	}
}

// Call sends a request and waits for a response.
func (c *Conn) Call(ctx context.Context, method string, params interface{}) (*RPCMessage, error) {
	var rawParams json.RawMessage
	if params != nil {
		data, err := json.Marshal(params)
		if err != nil {
			return nil, fmt.Errorf("marshal params: %w", err)
		}
		rawParams = data
	}
	return c.CallRaw(ctx, method, rawParams)
}

// CallRaw sends a request with raw params and waits for a response.
func (c *Conn) CallRaw(ctx context.Context, method string, params json.RawMessage) (*RPCMessage, error) {
	return c.callRaw(ctx, method, params, nil)
}

// callRaw closes an internal observer at the exact matched read boundary.
func (c *Conn) callRaw(ctx context.Context, method string, params json.RawMessage, onResponse func()) (*RPCMessage, error) {
	select {
	case <-c.closed:
		return nil, c.connectionClosedErr()
	default:
	}

	id := atomic.AddInt64(&c.nextID, 1)
	idRaw := json.RawMessage(fmt.Sprintf("%d", id))

	msg := &RPCMessage{
		JSONRPC: JSONRPCVersion,
		ID:      idRaw,
		Method:  method,
		Params:  params,
	}

	respCh := make(chan *RPCMessage, 1)
	key := string(idRaw)
	c.pendingMu.Lock()
	c.pending[key] = respCh
	if onResponse != nil {
		c.responseObservers[key] = onResponse
	}
	c.pendingMu.Unlock()
	defer func() {
		c.pendingMu.Lock()
		delete(c.responseObservers, key)
		c.pendingMu.Unlock()
	}()

	if err := c.SendMessage(msg); err != nil {
		c.pendingMu.Lock()
		delete(c.pending, key)
		c.pendingMu.Unlock()
		return nil, err
	}

	select {
	case <-ctx.Done():
		c.pendingMu.Lock()
		delete(c.pending, key)
		c.pendingMu.Unlock()
		return nil, ctx.Err()
	case <-c.closed:
		c.pendingMu.Lock()
		delete(c.pending, key)
		c.pendingMu.Unlock()
		return nil, c.connectionClosedErr()
	case resp, ok := <-respCh:
		if !ok {
			return nil, c.connectionClosedErr()
		}
		return resp, nil
	}
}

// Notify sends a JSON-RPC notification.
func (c *Conn) Notify(method string, params interface{}) error {
	var rawParams json.RawMessage
	if params != nil {
		data, err := json.Marshal(params)
		if err != nil {
			return fmt.Errorf("marshal params: %w", err)
		}
		rawParams = data
	}
	return c.NotifyRaw(method, rawParams)
}

// NotifyRaw sends a JSON-RPC notification with raw params.
func (c *Conn) NotifyRaw(method string, params json.RawMessage) error {
	msg := &RPCMessage{
		JSONRPC: JSONRPCVersion,
		Method:  method,
		Params:  params,
	}
	return c.SendMessage(msg)
}

// SendResponse sends a JSON-RPC response.
func (c *Conn) SendResponse(resp *RPCResponse) error {
	if resp.JSONRPC == "" {
		resp.JSONRPC = JSONRPCVersion
	}
	return c.send(resp)
}

// SendMessage sends a raw JSON-RPC message.
func (c *Conn) SendMessage(msg *RPCMessage) error {
	if msg.JSONRPC == "" {
		msg.JSONRPC = JSONRPCVersion
	}
	return c.send(msg)
}

func (c *Conn) send(msg interface{}) error {
	data, err := json.Marshal(msg)
	if err != nil {
		return fmt.Errorf("marshal message: %w", err)
	}

	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	return WriteLineMessage(c.writer, data)
}

func (c *Conn) handleRequest(msg *RPCMessage) (*RPCResponse, error) {
	c.handlerMu.RLock()
	handler := c.handler
	c.handlerMu.RUnlock()
	if handler == nil {
		return NewErrorResponse(msg.ID, ErrMethodNotFound, "method not found"), nil
	}
	return handler(msg)
}

func (c *Conn) deliverResponse(msg *RPCMessage) {
	key := string(msg.ID)
	c.pendingMu.Lock()
	ch, ok := c.pending[key]
	var observer func()
	if ok {
		delete(c.pending, key)
		observer = c.responseObservers[key]
		delete(c.responseObservers, key)
	}
	c.pendingMu.Unlock()
	if ok {
		if observer != nil {
			observer()
		}
		ch <- msg
	}
}

func (c *Conn) markClosed(err error) {
	if err == nil {
		err = io.EOF
	}
	c.closeOnce.Do(func() {
		c.closeErr.Store(err)
		c.pendingMu.Lock()
		pending := c.pending
		c.pending = make(map[string]chan *RPCMessage)
		c.responseObservers = make(map[string]func())
		c.pendingMu.Unlock()
		for _, ch := range pending {
			close(ch)
		}
		close(c.closed)
	})
}

func (c *Conn) connectionClosedErr() error {
	value := c.closeErr.Load()
	if value == nil {
		return ErrConnectionClosed
	}
	inner, ok := value.(error)
	if !ok || inner == nil {
		return ErrConnectionClosed
	}
	if errors.Is(inner, ErrConnectionClosed) {
		return inner
	}
	return fmt.Errorf("%w: %v", ErrConnectionClosed, inner)
}
