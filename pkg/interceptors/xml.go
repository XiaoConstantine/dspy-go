package interceptors

import (
	"context"
	"encoding/xml"
	"fmt"
	"html"
	"io"
	"strconv"
	"strings"
	"sync"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
)

// Explicit XML middleware takes precedence over Predict's inner defaults.
// Scope each phase to this invocation so nested modules still run their own.
type xmlFormatKey struct{}
type xmlParseKey struct{}

// XMLFormatModuleInterceptor modifies module inputs to request XML-formatted responses.
// This interceptor operates on the input side, injecting XML formatting instructions
// into the prompt to guide the LLM to produce structured XML output.
func XMLFormatModuleInterceptor(config XMLConfig) core.ModuleInterceptor {
	return func(ctx context.Context, inputs map[string]any, info *core.ModuleInfo, handler core.ModuleHandler, opts ...core.Option) (map[string]any, error) {
		if ctx.Value(xmlFormatKey{}) == info {
			return handler(ctx, inputs, opts...)
		}
		// Create modified inputs with XML formatting instructions
		modifiedInputs := make(map[string]any)
		for k, v := range inputs {
			modifiedInputs[k] = v
		}

		// Generate XML formatting instructions based on the signature
		xmlInstructions := generateXMLInstructions(info.Signature, config)

		// Inject XML instructions into the appropriate input field
		if err := injectXMLInstructions(modifiedInputs, xmlInstructions, info.Signature); err != nil {
			return nil, fmt.Errorf("failed to inject XML instructions: %w", err)
		}

		return handler(context.WithValue(ctx, xmlFormatKey{}, info), modifiedInputs, opts...)
	}
}

// XMLParseModuleInterceptor extracts structured data from XML responses.
// This interceptor operates on the output side, parsing XML-formatted LLM responses
// into structured field values according to the module's signature.
func XMLParseModuleInterceptor(config XMLConfig) core.ModuleInterceptor {
	parser := &XMLParser{
		config: config,
		cache:  make(map[string]*ParsedSignature),
	}

	return func(ctx context.Context, inputs map[string]any, info *core.ModuleInfo, handler core.ModuleHandler, opts ...core.Option) (map[string]any, error) {
		if ctx.Value(xmlParseKey{}) == info {
			return handler(ctx, inputs, opts...)
		}
		outputs, err := handler(context.WithValue(ctx, xmlParseKey{}, info), inputs, opts...)
		if err != nil {
			return nil, err
		}

		// Parse XML from the outputs
		parsedOutputs, err := parser.ParseXMLOutputs(ctx, outputs, info.Signature)
		if err != nil {
			if config.FallbackToText {
				// Return original outputs if parsing fails and fallback is enabled
				return outputs, nil
			}
			return nil, fmt.Errorf("XML parsing failed: %w", err)
		}

		return parsedOutputs, nil
	}
}

// XMLModuleInterceptor creates a combined interceptor that both formats requests and parses responses.
// This is a convenience function that chains the format and parse interceptors.
func XMLModuleInterceptor(config XMLConfig) core.ModuleInterceptor {
	formatInterceptor := XMLFormatModuleInterceptor(config)
	parseInterceptor := XMLParseModuleInterceptor(config)

	return core.ChainModuleInterceptors(formatInterceptor, parseInterceptor)
}

// XMLParser handles the actual XML parsing logic.
type XMLParser struct {
	config XMLConfig
	cache  map[string]*ParsedSignature
	mutex  sync.RWMutex
}

// ParsedSignature caches parsing information for a signature.
type ParsedSignature struct {
	FieldMap    map[string]core.OutputField
	TagMap      map[string]string // tag -> field name
	RequiredSet map[string]bool
}

// ParseXMLOutputs extracts structured data from XML-formatted outputs.
func (p *XMLParser) ParseXMLOutputs(ctx context.Context, outputs map[string]any, signature core.Signature) (map[string]any, error) {
	// Find the response field (usually the main output)
	responseText := p.findResponseText(outputs)
	if responseText == "" {
		return outputs, nil // No text to parse
	}

	// Check size limits
	if len(responseText) > int(p.config.MaxSize) {
		return nil, fmt.Errorf("XML response size (%d bytes) exceeds limit (%d bytes)",
			len(responseText), p.config.MaxSize)
	}

	// Parse with timeout
	ctx, cancel := context.WithTimeout(ctx, p.config.ParseTimeout)
	defer cancel()

	parsedFields, err := p.parseXMLWithTimeout(ctx, responseText, signature)
	if err != nil {
		return nil, err
	}

	// Merge parsed fields with original outputs
	result := make(map[string]any)
	for k, v := range outputs {
		result[k] = v
	}
	for k, v := range parsedFields {
		result[k] = v
	}

	return result, nil
}

// findResponseText locates the text content to parse from outputs.
func (p *XMLParser) findResponseText(outputs map[string]any) string {
	// First check for raw response preserved by Predict module in XML mode
	if rawResp, exists := outputs["__raw_response"]; exists {
		if textStr, ok := rawResp.(string); ok && textStr != "" {
			return textStr
		}
	}

	// Priority order for finding response text
	candidates := []string{"response", "output", "result", "answer", "text"}

	for _, candidate := range candidates {
		if text, exists := outputs[candidate]; exists {
			if textStr, ok := text.(string); ok && textStr != "" {
				return textStr
			}
		}
	}

	// Fallback: look for any string value that contains XML content
	for _, value := range outputs {
		if textStr, ok := value.(string); ok && textStr != "" {
			// Check if this string contains XML-like content
			if strings.Contains(textStr, "<") && strings.Contains(textStr, ">") {
				return textStr
			}
		}
	}

	// Final fallback: use first non-empty string value
	for _, value := range outputs {
		if textStr, ok := value.(string); ok && textStr != "" {
			return textStr
		}
	}

	return ""
}

// parseXMLWithTimeout parses XML with context timeout support.
func (p *XMLParser) parseXMLWithTimeout(ctx context.Context, responseText string, signature core.Signature) (map[string]any, error) {
	// Channel for result communication
	resultChan := make(chan parseResult, 1)

	go func() {
		result, err := p.parseXML(responseText, signature)
		resultChan <- parseResult{result: result, err: err}
	}()

	select {
	case <-ctx.Done():
		return nil, fmt.Errorf("XML parsing timeout: %w", ctx.Err())
	case res := <-resultChan:
		return res.result, res.err
	}
}

type parseResult struct {
	result map[string]any
	err    error
}

// parseXML performs the actual XML parsing in a single pass.
func (p *XMLParser) parseXML(responseText string, signature core.Signature) (map[string]any, error) {
	// Get or create cached signature info
	sigInfo := p.getSignatureInfo(signature)

	// Pre-validate XML if enabled
	if p.config.ValidateXML {
		if err := p.validateXMLSyntax(responseText); err != nil {
			return nil, fmt.Errorf("XML validation failed: %w", err)
		}
	}

	// Extract XML content (handle cases where XML is embedded in text)
	xmlContent := p.extractXMLContent(responseText)
	if xmlContent == "" {
		return nil, fmt.Errorf("no XML content found in response. Raw response: %s", responseText)
	}

	// Pre-process XML to escape common unescaped entities from LLM output
	xmlContent = p.escapeXMLEntities(xmlContent)

	fields := make(map[string]any)
	decoder := xml.NewDecoder(strings.NewReader(xmlContent))

	type tagState struct {
		name       string
		startIndex int64
		hasNested  bool
	}

	var stack []tagState

	for {
		// Get current byte offset before reading next token
		tokenPos := decoder.InputOffset()

		tok, err := decoder.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("XML decoding error: %w", err)
		}

		switch t := tok.(type) {
		case xml.StartElement:
			tagName := t.Name.Local

			// If we're already inside a tag, mark it as having nested content
			if len(stack) > 0 {
				stack[len(stack)-1].hasNested = true
			}

			stack = append(stack, tagState{
				name:       tagName,
				startIndex: tokenPos,
			})

			if p.config.MaxDepth > 0 && len(stack) > p.config.MaxDepth {
				return nil, fmt.Errorf("XML depth limit exceeded: %d", len(stack))
			}

		case xml.EndElement:
			if len(stack) == 0 {
				return nil, fmt.Errorf("unexpected end element: %s", t.Name.Local)
			}

			currentTag := stack[len(stack)-1]
			stack = stack[:len(stack)-1]

			if currentTag.name != t.Name.Local {
				return nil, fmt.Errorf("mismatched end element: expected %s, got %s", currentTag.name, t.Name.Local)
			}

			// Check if this tag matches one of our expected fields
			if fieldName, ok := sigInfo.TagMap[currentTag.name]; ok {
				endIndex := decoder.InputOffset()
				if int(currentTag.startIndex) < len(xmlContent) && int(endIndex) <= len(xmlContent) {
					content := xmlContent[currentTag.startIndex:endIndex]

					if !p.config.PreserveWhitespace {
						content = strings.TrimSpace(content)
					}

					// If this field contains no nested tags, unwrap it and unescape entities.
					// Structured fields (with nested tags) preserve original escaping.
					if !currentTag.hasNested {
						startIdx := strings.IndexByte(content, '>')
						endIdx := strings.LastIndexByte(content, '<')
						if startIdx != -1 && endIdx != -1 && startIdx < endIdx {
							content = content[startIdx+1 : endIdx]
						}
						// Strip any leading/trailing whitespace again after unwrapping,
						// if PreserveWhitespace is false
						if !p.config.PreserveWhitespace {
							content = strings.TrimSpace(content)
						}
						content = p.unescapeXMLEntities(content)
					}

					// Strip field name prefix if present (e.g., "answer: 366" -> "366")
					// This is needed because LLM includes both XML structure and text prefixes for stability
					content = p.stripFieldPrefix(content, fieldName)

					// Convert to expected type
					if field, exists := sigInfo.FieldMap[fieldName]; exists {
						typedValue, err := p.convertFieldValue(content, field)
						if err != nil {
							return nil, fmt.Errorf("field %s conversion failed: %w", fieldName, err)
						}
						fields[fieldName] = typedValue
					}
				}
			}
		}
	}

	if len(stack) > 0 {
		return nil, fmt.Errorf("%d unclosed XML tags: %s", len(stack), stack[0].name)
	}

	// Validate required fields if strict parsing is enabled
	if p.config.StrictParsing {
		if err := p.validateRequiredFields(fields, sigInfo); err != nil {
			return nil, err
		}
	}

	return fields, nil
}

// getSignatureInfo retrieves or creates cached signature parsing information.
func (p *XMLParser) getSignatureInfo(signature core.Signature) *ParsedSignature {
	key := p.signatureKey(signature)

	p.mutex.RLock()
	if cached, exists := p.cache[key]; exists {
		p.mutex.RUnlock()
		return cached
	}
	p.mutex.RUnlock()

	// Create new signature info
	sigInfo := &ParsedSignature{
		FieldMap:    make(map[string]core.OutputField),
		TagMap:      make(map[string]string),
		RequiredSet: make(map[string]bool),
	}

	for _, output := range signature.Outputs {
		sigInfo.FieldMap[output.Name] = output
		tagName := p.config.GetTagName(output.Name)
		sigInfo.TagMap[tagName] = output.Name
		sigInfo.RequiredSet[output.Name] = true // Consider all outputs required for now
		// Debug: show tag mapping
		// fmt.Printf("DEBUG: Field '%s' -> Tag '%s' (CustomTags: %v)\n", output.Name, tagName, p.config.CustomTags)
	}

	// Cache the result
	p.mutex.Lock()
	p.cache[key] = sigInfo
	p.mutex.Unlock()

	return sigInfo
}

// signatureKey generates a cache key for the signature.
func (p *XMLParser) signatureKey(signature core.Signature) string {
	var sb strings.Builder
	for _, output := range signature.Outputs {
		sb.WriteString(output.Name)
		sb.WriteString(":")
		sb.WriteString(string(output.Type))
		sb.WriteString(";")
	}
	return sb.String()
}

// validateXMLSyntax performs basic XML syntax validation.
func (p *XMLParser) validateXMLSyntax(xmlText string) error {
	decoder := xml.NewDecoder(strings.NewReader(xmlText))
	for {
		_, err := decoder.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
	}
	return nil
}

// extractXMLContent extracts XML from potentially mixed content.
func (p *XMLParser) extractXMLContent(text string) string {
	// First, strip markdown code blocks if present
	text = strings.TrimSpace(text)

	// Handle markdown code blocks (```xml ... ``` or ``` ... ```)
	if strings.HasPrefix(text, "```") {
		// Find the end of the opening fence
		startIdx := strings.Index(text, "\n")
		if startIdx != -1 {
			// Find the closing fence
			endIdx := strings.LastIndex(text, "```")
			if endIdx > startIdx {
				text = text[startIdx+1 : endIdx]
			}
		}
	}

	// Look for XML tags
	start := strings.Index(text, "<")
	if start == -1 {
		return ""
	}

	end := strings.LastIndex(text, ">")
	if end == -1 || end <= start {
		return ""
	}

	return strings.TrimSpace(text[start : end+1])
}

// convertFieldValue converts string content to the appropriate type.
func (p *XMLParser) convertFieldValue(content string, field core.OutputField) (any, error) {
	switch field.Type {
	case core.FieldTypeText, "":
		return content, nil
	case core.FieldTypeImage:
		// For image fields, return the content as-is (could be URL or description)
		return content, nil
	case core.FieldTypeAudio:
		// For audio fields, return the content as-is (could be URL or description)
		return content, nil
	default:
		// Try to infer type from content
		return p.inferTypeFromContent(content)
	}
}

// inferTypeFromContent attempts to infer and convert content type.
func (p *XMLParser) inferTypeFromContent(content string) (any, error) {
	content = strings.TrimSpace(content)

	// Try boolean
	if strings.EqualFold(content, "true") {
		return true, nil
	}
	if strings.EqualFold(content, "false") {
		return false, nil
	}

	// Try integer
	if intVal, err := strconv.ParseInt(content, 10, 64); err == nil {
		return intVal, nil
	}

	// Try float
	if floatVal, err := strconv.ParseFloat(content, 64); err == nil {
		return floatVal, nil
	}

	// Default to string
	return content, nil
}

// validateRequiredFields checks that all required fields are present.
func (p *XMLParser) validateRequiredFields(fields map[string]any, sigInfo *ParsedSignature) error {
	for fieldName := range sigInfo.RequiredSet {
		if _, exists := fields[fieldName]; !exists {
			return fmt.Errorf("required field missing: %s", fieldName)
		}
	}
	return nil
}

// escapeXMLEntities escapes common unescaped entities in LLM-generated XML.
func (p *XMLParser) escapeXMLEntities(xmlContent string) string {
	// Use a more comprehensive approach: escape all & that aren't already valid entities
	// First, temporarily mark valid entities to protect them
	validEntities := []string{"&amp;", "&lt;", "&gt;", "&quot;", "&apos;"}
	placeholders := make(map[string]string)

	// Protect existing valid entities
	for i, entity := range validEntities {
		placeholder := fmt.Sprintf("__ENTITY_%d__", i)
		placeholders[placeholder] = entity
		xmlContent = strings.ReplaceAll(xmlContent, entity, placeholder)
	}

	// Now escape all remaining & characters
	xmlContent = strings.ReplaceAll(xmlContent, "&", "&amp;")

	// Restore the protected entities
	for placeholder, entity := range placeholders {
		xmlContent = strings.ReplaceAll(xmlContent, placeholder, entity)
	}

	return xmlContent
}

// unescapeXMLEntities restores entities that were escaped for the XML decoder.
func (p *XMLParser) unescapeXMLEntities(content string) string {
	return html.UnescapeString(content)
}

// e.g., "answer: 366" -> "366", "rationale: thinking..." -> "thinking...".
func (p *XMLParser) stripFieldPrefix(content, fieldName string) string {
	// Check if content starts with "fieldname:" pattern (case-insensitive)
	prefix := fieldName + ":"
	if strings.HasPrefix(strings.ToLower(content), strings.ToLower(prefix)) {
		// Slice the string after the prefix (works regardless of casing)
		// then trim any whitespace/newlines
		return strings.TrimLeft(content[len(prefix):], " \n\t")
	}
	return content
}

// Helper functions for XML instruction generation

// generateXMLInstructions creates formatting instructions for the LLM.
func generateXMLInstructions(signature core.Signature, config XMLConfig) string {
	var sb strings.Builder

	sb.WriteString("Please format your response using the following XML structure:\n\n")

	// Generate example XML structure
	sb.WriteString("<response>\n")
	for _, output := range signature.Outputs {
		tagName := config.GetTagName(output.Name)

		if config.IncludeTypeHints {
			typeHint := getTypeHint(output.Type)
			sb.WriteString(fmt.Sprintf("  <%s>%s</%s>\n", tagName, typeHint, tagName))
		} else {
			description := output.Description
			if description == "" {
				description = output.Name // Use field name as fallback
			}
			sb.WriteString(fmt.Sprintf("  <%s>[your %s here]</%s>\n", tagName, description, tagName))
		}
	}
	sb.WriteString("</response>\n\n")

	// Add parsing requirements
	sb.WriteString("Requirements:\n")
	sb.WriteString("- Use exactly the XML tags shown above\n")
	sb.WriteString("- Ensure proper XML formatting with opening and closing tags\n")

	if config.StrictParsing {
		sb.WriteString("- Include ALL required fields\n")
	}

	if !config.PreserveWhitespace {
		sb.WriteString("- Avoid unnecessary whitespace within tags\n")
	}

	sb.WriteString("- Do not include any text outside the XML structure\n")

	return sb.String()
}

// injectXMLInstructions adds XML formatting instructions to the input.
func injectXMLInstructions(inputs map[string]any, instructions string, signature core.Signature) error {
	// Find the best input field to inject instructions into
	targetField := findInstructionTargetField(signature)
	if targetField == "" {
		return fmt.Errorf("no suitable input field found for XML instructions")
	}

	// Get current value and append instructions
	currentValue, exists := inputs[targetField]
	if !exists {
		inputs[targetField] = instructions
		return nil
	}

	// Convert to string and append
	currentStr := fmt.Sprintf("%v", currentValue)
	inputs[targetField] = currentStr + "\n\n" + instructions

	return nil
}

// findInstructionTargetField identifies the best input field for XML instructions.
func findInstructionTargetField(signature core.Signature) string {
	// Priority order for instruction injection
	preferredFields := []string{"instruction", "prompt", "query", "question", "input"}

	// First, try preferred field names
	for _, preferred := range preferredFields {
		for _, input := range signature.Inputs {
			if strings.EqualFold(input.Name, preferred) {
				return input.Name
			}
		}
	}

	// Fallback to first text field
	for _, input := range signature.Inputs {
		if input.Type == core.FieldTypeText || input.Type == "" {
			return input.Name
		}
	}

	// Last resort: use first input field
	if len(signature.Inputs) > 0 {
		return signature.Inputs[0].Name
	}

	return ""
}

// getTypeHint returns a type hint for XML instructions.
func getTypeHint(fieldType core.FieldType) string {
	switch fieldType {
	case core.FieldTypeText:
		return "[text content]"
	case core.FieldTypeImage:
		return "[image description or URL]"
	case core.FieldTypeAudio:
		return "[audio description or URL]"
	default:
		return "[content]"
	}
}

// ApplyXMLInterceptors selects native XML output when available. Other
// interceptable modules get XML formatting and parsing as middleware.
func ApplyXMLInterceptors(module core.Module, config XMLConfig) error {
	// A predictor must return the raw reply to the XML parser, not first
	// consume it with its text parser or another output format.
	if m, ok := module.(interface{ SetXMLConfig(XMLConfig) }); ok {
		m.SetXMLConfig(config)
		return nil
	}
	if interceptableModule, ok := module.(core.InterceptableModule); ok {
		xmlInterceptor := XMLModuleInterceptor(config)
		existing := interceptableModule.GetInterceptors()
		combined := append(existing, xmlInterceptor)
		interceptableModule.SetInterceptors(combined)
		return nil
	}
	return fmt.Errorf("module does not implement InterceptableModule")
}

// CreateXMLInterceptorChain creates a chain of XML and other interceptors.
func CreateXMLInterceptorChain(config XMLConfig, additionalInterceptors ...core.ModuleInterceptor) []core.ModuleInterceptor {
	formatInterceptor := XMLFormatModuleInterceptor(config)
	parseInterceptor := XMLParseModuleInterceptor(config)

	// Build chain: format -> additional interceptors -> parse
	chain := make([]core.ModuleInterceptor, 0, 2+len(additionalInterceptors))
	chain = append(chain, formatInterceptor)
	chain = append(chain, additionalInterceptors...)
	chain = append(chain, parseInterceptor)

	return chain
}

// ParseXMLAction parses an action string from ReAct module into tool name and arguments.
// This provides a centralized, robust XML parsing implementation for action strings.
// It handles security limits, entity escaping, and fallback logic.
func ParseXMLAction(actionStr string, config XMLConfig) (toolName string, arguments map[string]any, err error) {
	// Check size limits
	if len(actionStr) > int(config.MaxSize) {
		return "", nil, fmt.Errorf("action size (%d bytes) exceeds limit (%d bytes)",
			len(actionStr), config.MaxSize)
	}

	// Create a parser instance
	parser := &XMLParser{
		config: config,
		cache:  make(map[string]*ParsedSignature),
	}

	// Extract XML content from potentially mixed text
	xmlContent := parser.extractXMLContent(actionStr)
	if xmlContent == "" && config.FallbackToText {
		// Try to find XML in the raw string
		xmlContent = actionStr
	}
	if xmlContent == "" {
		return "", nil, fmt.Errorf("no valid XML found in action")
	}

	// Pre-process XML to escape common unescaped entities
	xmlContent = parser.escapeXMLEntities(xmlContent)

	// Parse the XML
	type XMLAction struct {
		XMLName   xml.Name `xml:"action"`
		ToolName  string   `xml:"tool_name"`
		Arguments struct {
			Args []struct {
				Key     string `xml:"key,attr"`
				Content string `xml:",chardata"`
			} `xml:"arg"`
		} `xml:"arguments"`
		Content string `xml:",chardata"` // For backward compatibility with simpler format
	}

	var xmlAction XMLAction
	if err := xml.Unmarshal([]byte(xmlContent), &xmlAction); err != nil {
		if config.FallbackToText {
			// Try a simpler format for backward compatibility
			// Check if it's just "finish" or similar
			actionStr = strings.TrimSpace(actionStr)
			if strings.ToLower(actionStr) == "finish" {
				return "finish", make(map[string]any), nil
			}
		}
		return "", nil, fmt.Errorf("XML parsing failed: %w", err)
	}

	// Extract tool name
	toolName = xmlAction.ToolName
	if toolName == "" && xmlAction.Content != "" {
		// Backward compatibility: check content field
		toolName = strings.TrimSpace(xmlAction.Content)
	}

	// Handle finish action
	if strings.ToLower(toolName) == "finish" {
		return "finish", make(map[string]any), nil
	}

	// Extract arguments
	arguments = make(map[string]any)
	for _, arg := range xmlAction.Arguments.Args {
		if arg.Key != "" {
			arguments[arg.Key] = arg.Content
		}
	}

	return toolName, arguments, nil
}
