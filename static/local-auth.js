import { setView } from "./app.js";

const API_BASE = String(window.FRACTALEDGE_API_BASE || "").replace(/\/$/, "");
const $ = id => document.getElementById(id);
let currentUser = null;
let csrfToken = null;
let authMode = "login";

async function authRequest(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (csrfToken && options.method && options.method !== "GET") {
    headers["X-CSRF-Token"] = csrfToken;
  }
  const response = await fetch(`${API_BASE}/api/auth${path}`, {
    ...options,
    headers,
    credentials: "include",
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Account service returned ${response.status}.`);
  }
  return data;
}

function setAuthMessage(text, error = false) {
  const message = $("authMessage");
  message.textContent = text;
  message.classList.toggle("error", error);
}

function updateAccountUI() {
  $("accountLabel").textContent = currentUser ? currentUser.display_name : "Guest session";
  $("accountButton").textContent = currentUser
    ? currentUser.display_name.trim().charAt(0).toUpperCase()
    : "G";
  $("accountButton").setAttribute(
    "aria-label",
    currentUser ? "Open profile" : "Open sign in",
  );
  $("headerSignIn").textContent = currentUser ? "Profile" : "Sign in";
  $("headerSignIn").onclick = () => setView(currentUser ? "profile" : "signin");
  $("profileEmail").textContent = currentUser
    ? currentUser.email
    : "Sign in to view your profile.";
  if (!currentUser) {
    $("profileName").value = "";
    $("profileWatchlist").value = "";
    $("riskProfile").value = "balanced";
    return;
  }
  $("profileName").value = currentUser.display_name;
  $("riskProfile").value = currentUser.risk_profile;
  $("profileWatchlist").value = currentUser.watchlist.join(", ");
}

async function loadCurrentUser() {
  try {
    const data = await authRequest("/me");
    currentUser = data.user;
    csrfToken = data.csrf_token;
    updateAccountUI();
  } catch (error) {
    currentUser = null;
    csrfToken = null;
    updateAccountUI();
    if (error.message !== "Sign in required.") setAuthMessage(error.message, true);
    if (location.hash === "#profile") setView("signin");
  }
}

function bindAuthentication() {
  $("accountButton").addEventListener("click", () => {
    setView(currentUser ? "profile" : "signin");
  });
  $("headerSignIn").addEventListener("click", () => {
    setView(currentUser ? "profile" : "signin");
  });
  document.querySelectorAll('[data-view="profile"]').forEach(button => {
    button.addEventListener("click", () => {
      if (!currentUser) {
        setView("signin");
        setAuthMessage("Sign in to open your private profile.");
      }
    });
  });
  document.querySelectorAll("[data-auth-mode]").forEach(button => {
    button.addEventListener("click", () => {
      authMode = button.dataset.authMode;
      const registering = authMode === "register";
      $("authHeading").textContent = registering ? "Create your account" : "Welcome back";
      $("displayNameField").hidden = !registering;
      $("authName").required = registering;
      $("authPassword").autocomplete = registering ? "new-password" : "current-password";
      $("authSubmit").textContent = registering ? "Create account" : "Sign in";
      document.querySelectorAll("[data-auth-mode]").forEach(option => {
        option.classList.toggle("primary", option.dataset.authMode === authMode);
      });
    });
  });
  $("authForm").addEventListener("submit", async event => {
    event.preventDefault();
    const registering = authMode === "register";
    const body = {
      email: $("authEmail").value,
      password: $("authPassword").value,
    };
    if (registering) body.display_name = $("authName").value;
    $("authSubmit").disabled = true;
    setAuthMessage(registering ? "Creating account…" : "Signing in…");
    try {
      const data = await authRequest(registering ? "/register" : "/login", {
        method: "POST",
        body: JSON.stringify(body),
      });
      currentUser = data.user;
      csrfToken = data.csrf_token;
      $("authPassword").value = "";
      updateAccountUI();
      setAuthMessage("Signed in.");
      setView("profile");
    } catch (error) {
      setAuthMessage(error.message, true);
    } finally {
      $("authSubmit").disabled = false;
    }
  });
  $("logout").addEventListener("click", async () => {
    try {
      await authRequest("/logout", { method: "POST", body: "{}" });
      currentUser = null;
      csrfToken = null;
      $("authEmail").value = "";
      $("authPassword").value = "";
      updateAccountUI();
      setView("signin");
      setAuthMessage("You have signed out.");
    } catch (error) {
      $("profileMessage").textContent = error.message;
      $("profileMessage").classList.add("error");
    }
  });
  $("profileForm").addEventListener("submit", async event => {
    event.preventDefault();
    if (!currentUser) return setView("signin");
    const watchlist = $("profileWatchlist").value
      .split(",")
      .map(value => value.trim())
      .filter(Boolean);
    try {
      const data = await authRequest("/profile", {
        method: "PATCH",
        body: JSON.stringify({
          display_name: $("profileName").value,
          risk_profile: $("riskProfile").value,
          watchlist,
        }),
      });
      currentUser = data.user;
      updateAccountUI();
      $("profileMessage").textContent = "Profile saved.";
      $("profileMessage").classList.remove("error");
    } catch (error) {
      $("profileMessage").textContent = error.message;
      $("profileMessage").classList.add("error");
    }
  });
}

bindAuthentication();
loadCurrentUser();
