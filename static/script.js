document.addEventListener('DOMContentLoaded', function() {
    // Dark Mode Toggle
    const darkModeToggle = document.getElementById('darkModeToggle');
    const body = document.body;
    
    // Initialize dark mode from localStorage or system preference
    function initializeDarkMode() {
        const savedMode = localStorage.getItem('darkMode');
        const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        
        if (savedMode === 'true' || (!savedMode && prefersDark)) {
            body.classList.add('dark-mode');
        }
    }
    
    // Toggle dark mode
    function toggleDarkMode() {
        body.classList.toggle('dark-mode');
        const isDark = body.classList.contains('dark-mode');
        localStorage.setItem('darkMode', isDark);
    }
    
    // Initialize on page load
    initializeDarkMode();
    
    // Add event listener to toggle button
    if (darkModeToggle) {
        darkModeToggle.addEventListener('click', toggleDarkMode);
    }

    // File upload functionality (only on index page)
    const fileInput = document.getElementById('fileInput');
    const uploadBox = document.getElementById('uploadBox');
    const previewSection = document.getElementById('previewSection');
    const previewImage = document.getElementById('previewImage');
    const predictBtn = document.getElementById('predictBtn');
    const resultSection = document.getElementById('resultSection');
    const resultText = document.getElementById('resultText');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceFill = document.getElementById('confidenceFill');
    const loading = document.getElementById('loading');
    const errorMessage = document.getElementById('errorMessage');

    let selectedFile = null;
    
    // Only initialize file upload if elements exist (i.e., on index page)
    if (!fileInput || !uploadBox) {
        return;
    }

    // File input change handler
    fileInput.addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (file) {
            selectedFile = file;
            displayPreview(file);
            hideError();
        }
    });

    // Drag and drop functionality
    uploadBox.addEventListener('dragover', function(e) {
        e.preventDefault();
        uploadBox.style.borderColor = '#68d391';
        uploadBox.style.background = '#f0fff4';
    });

    uploadBox.addEventListener('dragleave', function(e) {
        e.preventDefault();
        const isDark = body.classList.contains('dark-mode');
        uploadBox.style.borderColor = isDark ? '#4a5568' : '#a0aec0';
        uploadBox.style.background = isDark ? 'rgba(26, 32, 44, 0.5)' : '#f7fafc';
    });

    uploadBox.addEventListener('drop', function(e) {
        e.preventDefault();
        const isDark = body.classList.contains('dark-mode');
        uploadBox.style.borderColor = isDark ? '#4a5568' : '#a0aec0';
        uploadBox.style.background = isDark ? 'rgba(26, 32, 44, 0.5)' : '#f7fafc';
        
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            selectedFile = file;
            fileInput.files = e.dataTransfer.files;
            displayPreview(file);
            hideError();
        } else {
            showError('Please drop a valid image file');
        }
    });

    // Display image preview
    function displayPreview(file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            previewSection.style.display = 'block';
            resultSection.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }

    // Predict button click handler
    predictBtn.addEventListener('click', function() {
        if (!selectedFile) {
            showError('Please select an image first');
            return;
        }

        predictDisease(selectedFile);
    });

    // Predict disease function
    async function predictDisease(file) {
        // Hide previous results and show loading
        resultSection.style.display = 'none';
        loading.style.display = 'block';
        hideError();
        predictBtn.disabled = true;
        predictBtn.textContent = 'Processing...';

        // Create form data
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Prediction failed');
            }

            // Display results
            displayResults(data);
        } catch (error) {
            showError(error.message || 'An error occurred while predicting. Please try again.');
        } finally {
            loading.style.display = 'none';
            predictBtn.disabled = false;
            predictBtn.textContent = 'Predict Disease';
        }
    }

    // Display prediction results
    function displayResults(data) {
        resultText.textContent = data.result;
        confidenceValue.textContent = data.confidence;
        confidenceFill.style.width = data.confidence + '%';
        
        resultSection.style.display = 'block';
        
        // Scroll to results
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // Show error message
    function showError(message) {
        errorMessage.textContent = message;
        errorMessage.style.display = 'block';
        
        // Scroll to error
        errorMessage.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // Hide error message
    function hideError() {
        errorMessage.style.display = 'none';
    }
});

