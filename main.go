package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"maps"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/joho/godotenv"
)

var (
	AZURE_API_ENDPOINT string
	AZURE_API_VERSION  string
	AZURE_API_KEY      string
	PROXY_PORT         string
	ENABLE_LOGGING     bool
	LOG_FILE           string
)

// Session management
type Session struct {
	ID           string
	SystemPrompt string
	CreatedAt    time.Time
	LastUsed     time.Time
	RequestCount int
}

var (
	sessions      = make(map[string]*Session)
	sessionsMutex sync.RWMutex
)

// Request/Response structures
type Message struct {
	Role       string      `json:"role"`
	Content    interface{} `json:"content"` // Can be string or array for tool responses
	ToolCalls  interface{} `json:"tool_calls,omitempty"`
	ToolCallID string      `json:"tool_call_id,omitempty"`
	Name       string      `json:"name,omitempty"`
}

type ZedRequest struct {
	Prompt       string                 `json:"prompt,omitempty"`
	Messages     []Message              `json:"messages,omitempty"`
	Temperature  float64                `json:"temperature,omitempty"`
	MaxTokens    int                    `json:"max_tokens,omitempty"`
	ApiKey       string                 `json:"api_key,omitempty"`       // API key from Zed
	SessionID    string                 `json:"session_id,omitempty"`    // Session ID for custom prompts
	SystemPrompt string                 `json:"system_prompt,omitempty"` // Custom system prompt
	Tools        interface{}            `json:"tools,omitempty"`         // Tool definitions from Zed
	ToolChoice   interface{}            `json:"tool_choice,omitempty"`   // Tool choice from Zed
	Extra        map[string]interface{} `json:"-"`
}

// SSE event structure for filtering
type SSEChoice struct {
	Index int         `json:"index"`
	Delta interface{} `json:"delta"`
}

type SSEData struct {
	Choices []SSEChoice `json:"choices"`
	Model   string      `json:"model,omitempty"`
	Usage   interface{} `json:"usage,omitempty"`
}

// Logger structure
type RequestLogger struct {
	file   *os.File
	mutex  sync.Mutex
	stdout bool
}

var logger *RequestLogger

func init() {
	// Load .env file if present
	_ = godotenv.Load()

	AZURE_API_ENDPOINT = os.Getenv("AZURE_API_ENDPOINT")
	AZURE_API_VERSION = os.Getenv("AZURE_API_VERSION")
	AZURE_API_KEY = os.Getenv("AZURE_API_KEY")
	PROXY_PORT = os.Getenv("PROXY_PORT")
	if PROXY_PORT == "" {
		PROXY_PORT = ":8000"
	}

	// Logging configuration
	ENABLE_LOGGING = os.Getenv("ENABLE_LOGGING") == "true"
	LOG_FILE = os.Getenv("LOG_FILE")
	if LOG_FILE == "" {
		LOG_FILE = "proxy.log"
	}

	// Initialize logger
	if ENABLE_LOGGING {
		initLogger()
	}

	// Start session cleanup goroutine
	go cleanupSessions()
}

func initLogger() {
	logger = &RequestLogger{stdout: true}

	if LOG_FILE != "" && LOG_FILE != "stdout" {
		file, err := os.OpenFile(LOG_FILE, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			log.Printf("Failed to open log file %s: %v. Using stdout only.", LOG_FILE, err)
		} else {
			logger.file = file
			logger.stdout = false // Use file instead of stdout
			log.Printf("Logging to file: %s", LOG_FILE)
		}
	}
}

func (l *RequestLogger) Log(format string, args ...interface{}) {
	if l == nil || !ENABLE_LOGGING {
		return
	}

	l.mutex.Lock()
	defer l.mutex.Unlock()

	timestamp := time.Now().Format("2006-01-02 15:04:05.000")
	message := fmt.Sprintf("[%s] %s", timestamp, fmt.Sprintf(format, args...))

	if l.file != nil {
		fmt.Fprintln(l.file, message)
		l.file.Sync() // Ensure immediate write
	}

	if l.stdout || l.file == nil {
		log.Println(message)
	}
}

func (l *RequestLogger) Close() {
	if l != nil && l.file != nil {
		l.file.Close()
	}
}

// Custom unmarshal to capture extra fields
func (z *ZedRequest) UnmarshalJSON(data []byte) error {
	type Alias ZedRequest
	aux := &struct {
		*Alias
	}{
		Alias: (*Alias)(z),
	}

	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}

	// Capture all fields into a map first
	var allFields map[string]interface{}
	if err := json.Unmarshal(data, &allFields); err != nil {
		return err
	}

	// Remove known fields
	delete(allFields, "prompt")
	delete(allFields, "messages")
	delete(allFields, "temperature")
	delete(allFields, "max_tokens")
	delete(allFields, "api_key")
	delete(allFields, "session_id")
	delete(allFields, "system_prompt")
	delete(allFields, "tools")
	delete(allFields, "tool_choice")

	// Store remaining fields as extras
	z.Extra = allFields

	return nil
}

// Session management functions
func getOrCreateSession(sessionID string, systemPrompt string) *Session {
	sessionsMutex.Lock()
	defer sessionsMutex.Unlock()

	if sessionID == "" {
		sessionID = uuid.New().String()
	}

	session, exists := sessions[sessionID]
	if !exists {
		session = &Session{
			ID:           sessionID,
			SystemPrompt: systemPrompt,
			CreatedAt:    time.Now(),
			LastUsed:     time.Now(),
			RequestCount: 0,
		}
		sessions[sessionID] = session
		if logger != nil {
			logger.Log("New session created: %s", sessionID)
		}
	} else {
		session.LastUsed = time.Now()
		session.RequestCount++
		// Update system prompt if provided
		if systemPrompt != "" {
			session.SystemPrompt = systemPrompt
			if logger != nil {
				logger.Log("Session %s: System prompt updated", sessionID)
			}
		}
	}

	return session
}

func cleanupSessions() {
	ticker := time.NewTicker(1 * time.Hour)
	defer ticker.Stop()

	for range ticker.C {
		sessionsMutex.Lock()
		now := time.Now()
		for id, session := range sessions {
			// Remove sessions older than 24 hours
			if now.Sub(session.LastUsed) > 24*time.Hour {
				delete(sessions, id)
				if logger != nil {
					logger.Log("Session expired and removed: %s", id)
				}
			}
		}
		sessionsMutex.Unlock()
	}
}

func validateAndFixMessages(messages []Message) []Message {
	fixed := make([]Message, 0, len(messages))
	hasToolCall := false
	lastToolCallIndex := -1

	// First pass: identify tool calls and their positions
	for i, msg := range messages {
		if msg.ToolCalls != nil {
			hasToolCall = true
			lastToolCallIndex = i
		}
	}

	_ = hasToolCall       // Currently not used, but could be logged if needed
	_ = lastToolCallIndex // Currently not used, but could be logged if needed

	// Second pass: build the fixed message list
	for i, msg := range messages {
		// Skip orphaned tool responses (tool messages without preceding tool_calls)
		if msg.Role == "tool" {
			// Check if there's a preceding message with tool_calls
			foundToolCall := false
			for j := i - 1; j >= 0; j-- {
				if messages[j].ToolCalls != nil {
					foundToolCall = true
					break
				}
			}
			if !foundToolCall {
				if logger != nil {
					logger.Log("Skipping orphaned tool message at index %d", i)
				}
				continue // Skip this message
			}
		}

		// Ensure content is properly formatted
		if msg.Content == nil {
			msg.Content = ""
		}

		// For assistant messages with tool_calls, ensure content is not nil
		if msg.Role == "assistant" && msg.ToolCalls != nil {
			if msg.Content == nil || msg.Content == "" {
				msg.Content = ""
			}
		}

		fixed = append(fixed, msg)
	}

	return fixed
}

func transformRequest(zedPayload []byte, clientIP string) ([]byte, string, string, error) {
	var zedReq ZedRequest
	if err := json.Unmarshal(zedPayload, &zedReq); err != nil {
		return nil, "", "", err
	}

	// Determine which API key to use
	apiKey := AZURE_API_KEY
	if zedReq.ApiKey != "" {
		apiKey = zedReq.ApiKey
		if logger != nil {
			logger.Log("Using API key from request (IP: %s)", clientIP)
		}
	}

	// Get or create session
	session := getOrCreateSession(zedReq.SessionID, zedReq.SystemPrompt)

	// Determine system message
	systemMessage := Message{
		Role:    "system",
		Content: "You must always respond in markdown format.",
	}

	if session.SystemPrompt != "" {
		systemMessage.Content = session.SystemPrompt
	}

	var messages []Message

	// Handle both prompt-based and messages-based requests
	if zedReq.Prompt != "" {
		messages = []Message{
			systemMessage,
			{Role: "user", Content: zedReq.Prompt},
		}
		if logger != nil {
			logger.Log("Session %s: Prompt request from %s: %.100s...", session.ID, clientIP, zedReq.Prompt)
		}
	} else if len(zedReq.Messages) > 0 {
		// Validate and fix the message structure for tool calls
		zedReq.Messages = validateAndFixMessages(zedReq.Messages)

		// Check if first message is already a system message
		hasSystemMessage := false
		if len(zedReq.Messages) > 0 && zedReq.Messages[0].Role == "system" {
			hasSystemMessage = true
		}

		if hasSystemMessage {
			messages = zedReq.Messages
		} else {
			messages = append([]Message{systemMessage}, zedReq.Messages...)
		}

		if logger != nil {
			logger.Log("Session %s: Messages request from %s (%d messages)", session.ID, clientIP, len(zedReq.Messages))
			// Log if we detect tool calls
			for _, msg := range messages {
				if msg.ToolCalls != nil {
					logger.Log("Session %s: Request contains tool calls", session.ID)
					break
				}
				if msg.Role == "tool" {
					logger.Log("Session %s: Request contains tool responses", session.ID)
					break
				}
			}
		}
	} else {
		messages = []Message{systemMessage}
	}

	// Set defaults
	temperature := zedReq.Temperature
	if temperature == 0 {
		temperature = 0.7
	}

	maxTokens := zedReq.MaxTokens
	if maxTokens == 0 {
		maxTokens = 200
	}

	// Build Azure request
	azureReq := map[string]interface{}{
		"messages":    messages,
		"temperature": temperature,
		"max_tokens":  maxTokens,
		"stream":      true,
	}

	// Add tools if present in the request
	if zedReq.Tools != nil {
		azureReq["tools"] = zedReq.Tools
		if logger != nil {
			logger.Log("Session %s: Request includes tool definitions", session.ID)
		}
	}

	if zedReq.ToolChoice != nil {
		azureReq["tool_choice"] = zedReq.ToolChoice
	}

	// Add any extra parameters from the original request
	maps.Copy(azureReq, zedReq.Extra)

	payload, err := json.Marshal(azureReq)
	return payload, apiKey, session.ID, err
}

func getClientIP(r *http.Request) string {
	// Check X-Forwarded-For header first
	xff := r.Header.Get("X-Forwarded-For")
	if xff != "" {
		// Take the first IP if there are multiple
		ips := strings.Split(xff, ",")
		if len(ips) > 0 {
			return strings.TrimSpace(ips[0])
		}
	}

	// Check X-Real-IP header
	xri := r.Header.Get("X-Real-IP")
	if xri != "" {
		return xri
	}

	// Fall back to RemoteAddr
	ip := r.RemoteAddr
	// Remove port if present
	if idx := strings.LastIndex(ip, ":"); idx != -1 {
		ip = ip[:idx]
	}
	return ip
}

func handleProxy(w http.ResponseWriter, r *http.Request) {
	startTime := time.Now()
	clientIP := getClientIP(r)

	// Only handle POST requests
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		if logger != nil {
			logger.Log("Method not allowed from %s: %s", clientIP, r.Method)
		}
		return
	}

	// Read request body
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "Failed to read request body", http.StatusBadRequest)
		if logger != nil {
			logger.Log("Failed to read request from %s: %v", clientIP, err)
		}
		return
	}
	defer r.Body.Close()

	// Transform request for Azure
	azurePayload, apiKey, sessionID, err := transformRequest(body, clientIP)
	if err != nil {
		http.Error(w, "Invalid JSON from Zed", http.StatusBadRequest)
		if logger != nil {
			logger.Log("Invalid JSON from %s: %v", clientIP, err)
		}
		return
	}

	// Check if we have an API key
	if apiKey == "" {
		http.Error(w, "No API key provided. Set AZURE_API_KEY or pass api_key in request", http.StatusUnauthorized)
		if logger != nil {
			logger.Log("No API key available for request from %s", clientIP)
		}
		return
	}

	// Prepare Azure OpenAI request
	azureURL := fmt.Sprintf("%s/chat/completions?api-version=%s", AZURE_API_ENDPOINT, AZURE_API_VERSION)

	req, err := http.NewRequest("POST", azureURL, bytes.NewReader(azurePayload))
	if err != nil {
		http.Error(w, "Failed to create Azure request", http.StatusInternalServerError)
		if logger != nil {
			logger.Log("Failed to create Azure request for %s: %v", clientIP, err)
		}
		return
	}

	// Set headers
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("api-key", apiKey)
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("User-Agent", "Zed/0.178.5")

	// Make request to Azure
	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		http.Error(w, fmt.Sprintf("Error communicating with Azure OpenAI: %v", err), http.StatusBadGateway)
		if logger != nil {
			logger.Log("Azure API error for %s: %v", clientIP, err)
		}
		return
	}
	defer resp.Body.Close()

	// Check Azure response status
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		http.Error(w, fmt.Sprintf("Azure OpenAI error: %s", body), resp.StatusCode)
		if logger != nil {
			logger.Log("Azure API returned %d for %s: %s", resp.StatusCode, clientIP, body)
		}
		return
	}

	// Set SSE headers for response to Zed
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Session-ID", sessionID) // Return session ID to client

	// Create a flusher for SSE
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}

	// Track response metrics
	var tokenCount int
	var modelName string

	// Stream and filter response
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()

		// Pass through DONE signal
		if line == "data: [DONE]" {
			fmt.Fprintf(w, "%s\n\n", line)
			flusher.Flush()

			if logger != nil {
				duration := time.Since(startTime)
				logger.Log("Session %s: Request completed for %s (duration: %v, tokens: ~%d, model: %s)",
					sessionID, clientIP, duration, tokenCount, modelName)
			}
			continue
		}

		// Check if it's a data event
		if strings.HasPrefix(line, "data: ") {
			jsonStr := strings.TrimSpace(line[6:])
			if jsonStr == "" {
				continue
			}

			// Try to parse and filter
			var data SSEData
			if err := json.Unmarshal([]byte(jsonStr), &data); err == nil {
				// Skip if choices array is empty
				if len(data.Choices) == 0 {
					continue
				}

				// Track metrics
				tokenCount++
				if data.Model != "" && modelName == "" {
					modelName = data.Model
				}
			}

			// Forward the line (either couldn't parse or choices not empty)
			fmt.Fprintf(w, "%s\n", line)
			flusher.Flush()
		} else if line != "" {
			// Forward non-data lines
			fmt.Fprintf(w, "%s\n", line)
			flusher.Flush()
		} else {
			// Empty line (SSE event separator)
			fmt.Fprintf(w, "\n")
			flusher.Flush()
		}
	}

	if err := scanner.Err(); err != nil {
		if logger != nil {
			logger.Log("Error reading Azure stream for %s: %v", clientIP, err)
		}
	}
}

// Health check endpoint
func handleHealth(w http.ResponseWriter, r *http.Request) {
	sessionsMutex.RLock()
	activeSessions := len(sessions)
	sessionsMutex.RUnlock()

	health := map[string]interface{}{
		"status":          "healthy",
		"active_sessions": activeSessions,
		"uptime":          time.Since(startTime).String(),
		"logging_enabled": ENABLE_LOGGING,
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(health)
}

// Session info endpoint
func handleSessionInfo(w http.ResponseWriter, r *http.Request) {
	sessionID := r.URL.Query().Get("id")
	if sessionID == "" {
		http.Error(w, "Session ID required", http.StatusBadRequest)
		return
	}

	sessionsMutex.RLock()
	session, exists := sessions[sessionID]
	sessionsMutex.RUnlock()

	if !exists {
		http.Error(w, "Session not found", http.StatusNotFound)
		return
	}

	info := map[string]interface{}{
		"id":                session.ID,
		"created_at":        session.CreatedAt,
		"last_used":         session.LastUsed,
		"request_count":     session.RequestCount,
		"has_custom_prompt": session.SystemPrompt != "",
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(info)
}

var startTime = time.Now()

func main() {
	// Validate configuration
	if AZURE_API_ENDPOINT == "" || AZURE_API_VERSION == "" {
		log.Fatal("AZURE_API_ENDPOINT and AZURE_API_VERSION must be set in environment or .env file")
	}

	if AZURE_API_KEY == "" {
		log.Println("WARNING: AZURE_API_KEY not set. API key must be provided in each request.")
	}

	// Set up routes
	http.HandleFunc("/", handleProxy)
	http.HandleFunc("/health", handleHealth)
	http.HandleFunc("/session", handleSessionInfo)

	log.Printf("===========================================")
	log.Printf("Azure OpenAI Proxy Server for Zed IDE")
	log.Printf("===========================================")
	log.Printf("Port: %s", PROXY_PORT)
	log.Printf("Endpoint: %s", AZURE_API_ENDPOINT)
	log.Printf("API Version: %s", AZURE_API_VERSION)
	log.Printf("Logging: %v (File: %s)", ENABLE_LOGGING, LOG_FILE)
	log.Printf("API Key: %v", AZURE_API_KEY != "")
	log.Printf("===========================================")
	log.Printf("Configure Zed to use: http://localhost%s", PROXY_PORT)
	log.Printf("Health check: http://localhost%s/health", PROXY_PORT)
	log.Printf("===========================================")

	// Cleanup on exit
	defer func() {
		if logger != nil {
			logger.Log("Server shutting down")
			logger.Close()
		}
	}()

	if err := http.ListenAndServe(PROXY_PORT, nil); err != nil {
		log.Fatal("Server failed to start:", err)
	}
}
