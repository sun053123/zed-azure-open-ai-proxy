package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"

	"github.com/joho/godotenv"
)

var (
	AZURE_API_ENDPOINT string
	AZURE_API_VERSION  string
	AZURE_API_KEY      string
	PROXY_PORT         string
)

// Request/Response structures
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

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
}

type ZedRequest struct {
	Prompt      string                 `json:"prompt,omitempty"`
	Messages    []Message              `json:"messages,omitempty"`
	Temperature float64                `json:"temperature,omitempty"`
	MaxTokens   int                    `json:"max_tokens,omitempty"`
	Extra       map[string]interface{} `json:"-"`
}

type AzureRequest struct {
	Messages    []Message `json:"messages"`
	Temperature float64   `json:"temperature"`
	MaxTokens   int       `json:"max_tokens"`
	Stream      bool      `json:"stream"`
}

// SSE event structure for filtering
type SSEChoice struct {
	Index int         `json:"index"`
	Delta interface{} `json:"delta"`
}

type SSEData struct {
	Choices []SSEChoice `json:"choices"`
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

	// Store remaining fields as extras
	z.Extra = allFields

	return nil
}

func transformRequest(zedPayload []byte) ([]byte, error) {
	var zedReq ZedRequest
	if err := json.Unmarshal(zedPayload, &zedReq); err != nil {
		return nil, err
	}

	// System message for markdown formatting (necessary for code highlighting)
	systemMessage := Message{
		Role:    "system",
		Content: "You must always respond in markdown format.",
	}

	var messages []Message

	// Handle both prompt-based and messages-based requests
	if zedReq.Prompt != "" {
		messages = []Message{
			systemMessage,
			{Role: "user", Content: zedReq.Prompt},
		}
	} else if len(zedReq.Messages) > 0 {
		messages = append([]Message{systemMessage}, zedReq.Messages...)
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
		maxTokens = 4096
	}

	// Build Azure request
	azureReq := map[string]interface{}{
		"messages":    messages,
		"temperature": temperature,
		"max_tokens":  maxTokens,
		"stream":      true,
	}

	// Add any extra parameters from the original request
	for k, v := range zedReq.Extra {
		azureReq[k] = v
	}

	return json.Marshal(azureReq)
}

func handleProxy(w http.ResponseWriter, r *http.Request) {
	// Only handle POST requests
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	// Read request body
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "Failed to read request body", http.StatusBadRequest)
		return
	}
	defer r.Body.Close()

	// Transform request for Azure
	azurePayload, err := transformRequest(body)
	if err != nil {
		http.Error(w, "Invalid JSON from Zed", http.StatusBadRequest)
		return
	}

	// Prepare Azure OpenAI request
	azureURL := fmt.Sprintf("%s/chat/completions?api-version=%s", AZURE_API_ENDPOINT, AZURE_API_VERSION)

	req, err := http.NewRequest("POST", azureURL, bytes.NewReader(azurePayload))
	if err != nil {
		http.Error(w, "Failed to create Azure request", http.StatusInternalServerError)
		return
	}

	// Set headers
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("api-key", AZURE_API_KEY)
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("User-Agent", "Zed/0.178.5")

	// Make request to Azure
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		http.Error(w, fmt.Sprintf("Error communicating with Azure OpenAI: %v", err), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	// Check Azure response status
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		http.Error(w, fmt.Sprintf("Azure OpenAI error: %s", body), resp.StatusCode)
		return
	}

	// Set SSE headers for response to Zed
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	// Create a flusher for SSE
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}

	// Stream and filter response
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()

		// Pass through DONE signal
		if line == "data: [DONE]" {
			fmt.Fprintf(w, "%s\n\n", line)
			flusher.Flush()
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
			}

			// Forward the line (either couldn't parse or choices not empty)
			fmt.Fprintf(w, "%s\n", line)
			flusher.Flush()
		} else if line != "" {
			// Forward non-data lines (shouldn't happen with Azure, but for completeness)
			fmt.Fprintf(w, "%s\n", line)
			flusher.Flush()
		} else {
			// Empty line (SSE event separator)
			fmt.Fprintf(w, "\n")
			flusher.Flush()
		}
	}

	if err := scanner.Err(); err != nil {
		log.Printf("Error reading Azure stream: %v", err)
	}
}

func main() {
	http.HandleFunc("/", handleProxy)

	log.Printf("Starting Azure OpenAI proxy server on port %s", PROXY_PORT)
	log.Printf("Configure Zed to use: http://localhost%s", PROXY_PORT)

	if err := http.ListenAndServe(PROXY_PORT, nil); err != nil {
		log.Fatal("Server failed to start:", err)
	}
}
