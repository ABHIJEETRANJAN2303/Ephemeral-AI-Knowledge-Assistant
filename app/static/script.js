
let sessionId = null;

const fileInput = document.getElementById("file-input");
const uploadButton = document.getElementById("upload-button");
const uploadStatus = document.getElementById("upload-status");

const uploadSection = document.getElementById("upload-section");
const chatSection = document.getElementById("chat-section");
const documentInfo = document.getElementById("document-info");

const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendButton = document.getElementById("send-button");
const chatMessages = document.getElementById("chat-messages");

const clearButton = document.getElementById("clear-session");


// Upload document
uploadButton.addEventListener("click", async () => {
    const file = fileInput.files[0];

    if (!file) {
        uploadStatus.textContent = "Please select a document first.";
        return;
    }

    uploadButton.disabled = true;
    uploadStatus.textContent = "Uploading and processing document...";

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Upload failed.");
        }

        sessionId = data.session_id;

        documentInfo.textContent =
            `Document: ${data.filename} | ${data.total_chunks} chunks`;

        uploadSection.classList.add("hidden");
        chatSection.classList.remove("hidden");
        clearButton.disabled = false;

        chatMessages.innerHTML = "";

        addMessage(
            "assistant",
            "Your document is ready. Ask me anything about it."
        );

    } catch (error) {
        uploadStatus.textContent = error.message;
    } finally {
        uploadButton.disabled = false;
    }
});


// Send chat message
chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const question = questionInput.value.trim();

    if (!question || !sessionId) {
        return;
    }

    addMessage("user", question);

    questionInput.value = "";
    questionInput.disabled = true;
    sendButton.disabled = true;

    const loadingMessage = addMessage("assistant", "Thinking...");

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                session_id: sessionId,
                question: question
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Unable to get an answer.");
        }

        loadingMessage.remove();

        let answer = data.answer;

        if (data.sources && data.sources.length > 0) {
            const sourceText = data.sources.map(source => {
                return source.page
                    ? `${source.source} (Page ${source.page})`
                    : source.source;
            }).join("\n");

            answer += "\n\nSources:\n" + sourceText;
        }

        addMessage("assistant", answer);

    } catch (error) {
        loadingMessage.textContent = error.message;
    } finally {
        questionInput.disabled = false;
        sendButton.disabled = false;
        questionInput.focus();
    }
});


// Display a chat message safely
function addMessage(role, content) {
    const message = document.createElement("div");

    message.className = `message ${role}`;
    message.textContent = content;

    chatMessages.appendChild(message);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return message;
}

fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];

    document.getElementById("file-name").textContent =
        file ? file.name : "Attach a document";
});

clearButton.addEventListener("click", async () => {
    if (sessionId) {
        clearButton.disabled = true;

        try {
            const response = await fetch(
                `/session/${encodeURIComponent(sessionId)}`,
                { method: "DELETE" }
            );

            if (!response.ok) {
                throw new Error("Unable to clear session.");
            }

        } catch (error) {
            alert(error.message);
            clearButton.disabled = false;
            return;
        }
    }

    // Reset frontend state
    sessionId = null;

    fileInput.value = "";
    document.getElementById("file-name").textContent =
        "Attach a document";

    uploadStatus.textContent = "";
    questionInput.value = "";

    chatMessages.innerHTML = `
        <div class="message assistant">
            Your document is ready. Ask me anything about it.
        </div>
    `;

    documentInfo.textContent = "";

    chatSection.classList.add("hidden");
    uploadSection.classList.remove("hidden");

    clearButton.disabled = true;
});

window.addEventListener("pagehide", () => {
    if (!sessionId) return;

    fetch(`/session/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
        keepalive: true
    });
});