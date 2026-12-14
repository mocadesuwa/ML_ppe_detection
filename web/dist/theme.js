"use strict";
(() => {
    const storageKey = "goggles-theme";
    const root = document.documentElement;
    const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
    function readSavedTheme() {
        try {
            const saved = window.localStorage.getItem(storageKey);
            return saved === "dark" || saved === "light" ? saved : null;
        }
        catch {
            return null;
        }
    }
    let savedTheme = readSavedTheme();
    let followsSystem = savedTheme === null;
    function setTheme(theme) {
        const changed = root.dataset.theme !== theme;
        root.dataset.theme = theme;
        root.style.colorScheme = theme;
        const button = document.getElementById("theme-toggle");
        if (button) {
            const dark = theme === "dark";
            button.setAttribute("aria-checked", String(dark));
            button.setAttribute("title", dark ? "切换到浅色模式" : "切换到深色模式");
            const label = document.getElementById("theme-mode-label");
            if (label) {
                label.textContent = dark ? "深色" : "浅色";
            }
        }
        if (changed) {
            document.dispatchEvent(new Event("goggles-themechange"));
        }
    }
    setTheme(savedTheme ?? (systemTheme.matches ? "dark" : "light"));
    systemTheme.addEventListener("change", (event) => {
        if (followsSystem) {
            setTheme(event.matches ? "dark" : "light");
        }
    });
    window.addEventListener("storage", (event) => {
        if (event.key !== storageKey) {
            return;
        }
        savedTheme = event.newValue === "dark" || event.newValue === "light" ? event.newValue : null;
        followsSystem = savedTheme === null;
        setTheme(savedTheme ?? (systemTheme.matches ? "dark" : "light"));
    });
    window.addEventListener("DOMContentLoaded", () => {
        const button = document.getElementById("theme-toggle");
        if (!button) {
            return;
        }
        setTheme(root.dataset.theme === "dark" ? "dark" : "light");
        button.addEventListener("click", () => {
            const next = root.dataset.theme === "dark" ? "light" : "dark";
            followsSystem = false;
            savedTheme = next;
            try {
                window.localStorage.setItem(storageKey, next);
            }
            catch {
                // Keep the chosen theme active for this page even when storage is unavailable.
            }
            setTheme(next);
        });
    });
})();
