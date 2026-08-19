(function () {
  const API_URL = "https://caption-craft-backend-2vrk.onrender.com";

  const STYLES = [
    { id: "casual", label: "Casual" },
    { id: "professional", label: "Professional" },
    { id: "funny", label: "Funny" },
    { id: "poetic", label: "Poetic" },
    { id: "motivational", label: "Motivational" },
  ];

  // SVG strings matching the line-art uploaded icons
  const MOON_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>`;
  const SUN_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>`;

  // Helper SVGs for UI events
  const ICON_SUCCESS = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 18px; height: 18px; margin-right: 8px;"><path d="M20 6L9 17l-5-5"></path></svg>`;
  const ICON_ERROR = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 18px; height: 18px; margin-right: 8px;"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>`;
  const ICON_WARN = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 18px; height: 18px; margin-right: 8px;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>`;
  const ICON_SPINNER = `<svg class="spinner" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 18px; height: 18px; margin-right: 8px;"><line x1="12" y1="2" x2="12" y2="6"></line><line x1="12" y1="18" x2="12" y2="22"></line><line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line><line x1="2" y1="12" x2="6" y2="12"></line><line x1="18" y1="12" x2="22" y2="12"></line><line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line><line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line></svg>`;

  let selectedStyle = "casual";
  let isDark = false;

  const themeBtn = document.getElementById("themeToggle");
  const uploadZone = document.getElementById("uploadZone");
  const fileInput = document.getElementById("fileInput");
  const previewWrap = document.getElementById("previewWrap");
  const previewImg = document.getElementById("previewImg");
  const styleChips = document.getElementById("styleChips");
  const generateBtn = document.getElementById("generateBtn");
  const captionsArea = document.getElementById("captionsArea");
  const toastContainer = document.getElementById("toastContainer");

  // Initial Theme Icon
  themeBtn.innerHTML = MOON_SVG;

  themeBtn.onclick = () => {
    isDark = !isDark;
    document.documentElement.classList.toggle("dark", isDark);
    themeBtn.innerHTML = isDark ? SUN_SVG : MOON_SVG;
  };

  // Initialize Chips
  STYLES.forEach(s => {
    const chip = document.createElement("button");
    chip.className = "style-chip" + (s.id === selectedStyle ? " active" : "");
    chip.textContent = s.label;
    chip.onclick = () => {
      selectedStyle = s.id;
      document.querySelectorAll(".style-chip").forEach(c => c.classList.remove("active"));
      chip.classList.add("active");
    };
    styleChips.appendChild(chip);
  });

  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showToast(ICON_WARN + "Please select a valid image file.");
      return;
    }

    const reader = new FileReader();

    reader.onload = (e) => {
      previewImg.src = e.target.result;
      uploadZone.classList.add("hidden");
      previewWrap.classList.remove("hidden");
    };

    reader.readAsDataURL(file);
  }

  uploadZone.onclick = () => fileInput.click();
  fileInput.onchange = (e) => handleFile(e.target.files[0]);

  document.getElementById("changeBtn").onclick = () => fileInput.click();

  document.getElementById("deleteBtn").onclick = async () => {
    const file = fileInput.files[0];

    if (file) {
      // Send a request to the server to delete the uploaded image
      try {
        await fetch(`${API_URL}/delete`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({ filename: file.name })
        });
      } catch (err) {
        console.error("Failed to delete file from server:", err);
      }
    }

    // Reset UI
    fileInput.value = "";
    previewWrap.classList.add("hidden");
    uploadZone.classList.remove("hidden");
    captionsArea.innerHTML = "";

    showToast(`
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 18px; height: 18px; margin-right: 8px;">
        <polyline points="3 6 5 6 21 6"></polyline>
        <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
        <line x1="10" y1="11" x2="10" y2="17"></line>
        <line x1="14" y1="11" x2="14" y2="17"></line>
      </svg>
      Upload reset
    `);
  };

  generateBtn.onclick = async () => {
    if (!fileInput.files[0]) {
      showToast(ICON_WARN + "Please upload an image first!");
      return;
    }

    generateBtn.disabled = true;
    generateBtn.innerHTML = ICON_SPINNER + '<span>Crafting...</span>';

    // Show skeleton loaders while processing
    captionsArea.innerHTML = "";

    for (let i = 0; i < 4; i++) {
      const skel = document.createElement("div");
      skel.className = "caption-card skeleton-card";
      skel.innerHTML = `
        <div class="skeleton-line"></div>
        <div class="skeleton-line w75"></div>
        <div class="skeleton-line w50"></div>
      `;
      captionsArea.appendChild(skel);
    }

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);
    formData.append("style", selectedStyle);

    try {
      const res = await fetch(`${API_URL}/generate`, {
        method: "POST",
        body: formData
      });

      const data = await res.json();

      if (data.error) throw new Error(data.error);

      captionsArea.innerHTML = "";

      data.captions.forEach(item => {
        const card = document.createElement("div");
        card.className = "caption-card";

        card.innerHTML = `
          <p class="caption-text">${item.caption}</p>
          <p class="caption-hashtags" style="color:var(--primary); font-size:0.85rem; margin-top:0.6rem; font-weight:600;">${item.hashtags}</p>
          <div class="caption-actions">
            <button class="btn-copy" style="display: inline-flex; align-items: center; gap: 6px;">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 16px; height: 16px;">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
              Copy
            </button>
          </div>`;

        card.querySelector(".btn-copy").onclick = () => {
          const fullText = `${item.caption}\n\n${item.hashtags}`;
          navigator.clipboard.writeText(fullText);
          showToast(ICON_SUCCESS + "Copied to clipboard!");
        };

        captionsArea.appendChild(card);
      });

      showToast(ICON_SUCCESS + "Captions generated!");
    } catch (err) {
      showToast(ICON_ERROR + "Error: " + err.message);

      captionsArea.innerHTML = `<div style="text-align:center; padding:2rem; color:var(--destructive); display: flex; align-items: center; justify-content: center;">${ICON_ERROR}Failed to generate. Please try again.</div>`;
    } finally {
      generateBtn.disabled = false;

      generateBtn.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width: 20px; height: 20px; margin-right: 6px;">
          <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1-1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"></path>
          <path d="M19 3v4"></path>
          <path d="M17 5h4"></path>
          <path d="M5 17v4"></path>
          <path d="M3 19h4"></path>
        </svg>
        <span>Generate Captions</span>`;
    }
  };

  // Toast notification system
  function showToast(msg) {
    const t = document.createElement("div");
    t.className = "toast";

    // Ensure SVGs and text align perfectly
    t.style.display = "flex";
    t.style.alignItems = "center";

    // Using innerHTML instead of textContent so our SVG strings render
    t.innerHTML = msg;

    if (toastContainer) {
      toastContainer.appendChild(t);

      setTimeout(() => {
        t.style.opacity = "0";
        t.style.transition = "0.3s";

        setTimeout(() => t.remove(), 300);
      }, 2500);
    }
  }
})();