document.addEventListener('DOMContentLoaded', function() {
    const chatMessages = document.getElementById('chatMessages');
    const userInput = document.getElementById('userInput');
    const sendButton = document.getElementById('sendButton');
    const systemStatus = document.getElementById('systemStatus');
    const sourcesList = document.getElementById('sourcesList');
    
    const API_BASE = 'http://localhost:5000/api';
    
    // Check system status on load
    checkSystemStatus();
    
    // Event listeners
    sendButton.addEventListener('click', handleUserMessage);
    userInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleUserMessage();
        }
    });
    
    function checkSystemStatus() {
        fetch(`${API_BASE}/status`)
            .then(response => response.json())
            .then(data => {
                if (data.initialized) {
                    systemStatus.textContent = 'System ready';
                    systemStatus.style.backgroundColor = 'rgba(46, 204, 113, 0.2)';
                } else {
                    systemStatus.textContent = 'System not ready. Add Excel files to data folder and reload.';
                    systemStatus.style.backgroundColor = 'rgba(231, 76, 60, 0.2)';
                }
            })
            .catch(error => {
                systemStatus.textContent = 'Cannot connect to server';
                systemStatus.style.backgroundColor = 'rgba(231, 76, 60, 0.2)';
                console.error('Error checking system status:', error);
            });
    }
    
    function handleUserMessage() {
        const message = userInput.value.trim();
        if (!message) return;
        
        // Add user message to chat
        addMessageToChat(message, 'user');
        userInput.value = '';
        
        // Add thinking indicator
        const thinkingElement = addMessageToChat('Thinking...', 'bot', true);
        
        // Send query to backend
        fetch(`${API_BASE}/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ question: message })
        })
        .then(response => response.json())
        .then(data => {
            // Remove thinking indicator
            chatMessages.removeChild(thinkingElement);
            
            if (data.error) {
                addMessageToChat(`Error: ${data.error}`, 'bot');
            } else {
                // Add bot response
                addMessageToChat(data.answer, 'bot');
                
                // Update sources
                updateSources(data.source_documents);
            }
        })
        .catch(error => {
            // Remove thinking indicator
            chatMessages.removeChild(thinkingElement);
            
            addMessageToChat('Sorry, there was an error processing your request.', 'bot');
            console.error('Error:', error);
        });
    }
    
    function addMessageToChat(message, sender, isThinking = false) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        if (isThinking) contentDiv.classList.add('thinking');
        contentDiv.textContent = message;
        
        messageDiv.appendChild(contentDiv);
        chatMessages.appendChild(messageDiv);
        
        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
        
        return messageDiv;
    }
    
    function updateSources(sources) {
        if (!sources || sources.length === 0) {
            sourcesList.innerHTML = '<p>No sources referenced</p>';
            return;
        }
        
        let sourcesHTML = '';
        sources.forEach(source => {
            sourcesHTML += `
                <div class="source-item">
                    <div class="source-title">${source.source} (${source.sheet})</div>
                    <div class="source-content">${source.content}</div>
                </div>
            `;
        });
        
        sourcesList.innerHTML = sourcesHTML;
    }
});