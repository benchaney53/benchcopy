(() => {
    // Theme toggle functionality
    const themeToggle = document.getElementById('theme-toggle');
    const themeIcon = document.getElementById('theme-icon');
    const themeText = document.getElementById('theme-text');
    const body = document.body;

    // Check for saved theme preference or default to dark
    const savedTheme = localStorage.getItem('theme') || 'dark';
    if (savedTheme === 'light') {
        body.classList.add('light-mode');
        updateThemeToggle(true);
    }

    themeToggle.addEventListener('click', () => {
        body.classList.toggle('light-mode');
        const isLight = body.classList.contains('light-mode');
        localStorage.setItem('theme', isLight ? 'light' : 'dark');
        updateThemeToggle(isLight);
    });

    function updateThemeToggle(isLight) {
        if (isLight) {
            themeIcon.className = 'fa-solid fa-moon theme-toggle-icon';
            themeText.textContent = 'Dark';
        } else {
            themeIcon.className = 'fa-solid fa-sun theme-toggle-icon';
            themeText.textContent = 'Light';
        }
    }
})();
