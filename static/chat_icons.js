// Gradio ChatInterface hover-only, icon-only actions (zero visible text labels):
// Prompts (on hover): Copy (all), Edit (last prompt)
// Responses (on hover): Copy, Good, Bad (+reason -> fix), Reset, Send / Export (/share/<id>)
(function () {
  if (window.__somiGradioIconsInit) return;
  window.__somiGradioIconsInit = true;

  const SVG_ICONS = {
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    edit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>',
    good: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3 3 0 0 1 3 3.88Z"/></svg>',
    bad: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3 3 0 0 1-3-3.88Z"/></svg>',
    reset: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>',
    export: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 2 11 13"/><path d="M22 2 15 22 11 13 2 9 22 2Z"/></svg>'
  };

  function getSessionId() {
    let s = localStorage.getItem("somi_session");
    if (!s || !/^sess_[0-9a-f-]{32,}$/i.test(s)) {
      const uid = (window.crypto && typeof crypto.randomUUID === "function")
        ? crypto.randomUUID()
        : "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, c => {
            const r = (Math.random() * 16) | 0;
            return (c === "x" ? r : (r & 0x3) | 0x8).toString(16);
          });
      s = "sess_" + uid;
      localStorage.setItem("somi_session", s);
    }
    return s;
  }

  function isUserMsg(el) {
    return el.classList.contains("user") || Boolean(el.closest(".user, .user-row, [data-testid='user']"));
  }

  function getText(el) {
    const clone = el.cloneNode(true);
    clone.querySelectorAll(".msg-actions, .bad-box, .share-note-pill, .edit-inline-wrap").forEach(n => n.remove());
    return (clone.innerText || clone.textContent || "").trim();
  }

  function findPrecedingPrompt(messages, idx) {
    for (let i = idx - 1; i >= 0; i--) {
      if (isUserMsg(messages[i])) {
        return getText(messages[i]);
      }
    }
    const allUsers = messages.filter(isUserMsg);
    return allUsers.length ? getText(allUsers[allUsers.length - 1]) : "";
  }

  function findFollowingBot(messages, idx) {
    for (let i = idx + 1; i < messages.length; i++) {
      if (!isUserMsg(messages[i])) {
        return messages[i];
      }
    }
    return null;
  }

  function makeIconBtn(svgHtml, titleText, extraClass) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.innerHTML = svgHtml;
    btn.title = titleText;
    btn.setAttribute("aria-label", titleText);
    btn.className = extraClass ? ("somi-icon-btn " + extraClass) : "somi-icon-btn";
    return btn;
  }

  async function regenerateReply(promptText, reasonText) {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: promptText || "Hello" }],
        session_id: getSessionId(),
        retry: true,
        feedback_reason: reasonText || null,
        stream: false
      })
    });
    const data = await res.json();
    return data.choices?.[0]?.message?.content || "";
  }

  function collectMessages() {
    return [...document.querySelectorAll(".message")].filter(el => !el.parentElement?.closest(".message"));
  }

  function refreshActions() {
    const messages = collectMessages();
    if (!messages.length) return;

    const userMsgs = messages.filter(isUserMsg);
    const lastUserEl = userMsgs.length ? userMsgs[userMsgs.length - 1] : null;
    const botMsgs = messages.filter(m => !isUserMsg(m));
    const lastBotEl = botMsgs.length ? botMsgs[botMsgs.length - 1] : null;

    messages.forEach(m => {
      const existingEdit = m.querySelector(".somi-edit-btn");
      if (existingEdit && m !== lastUserEl) {
        existingEdit.remove();
      }
      const existingReset = m.querySelector(".somi-reset-btn");
      if (existingReset && m !== lastBotEl) {
        existingReset.remove();
      }
    });

    messages.forEach((msg, idx) => {
      if (msg.dataset.hasActions === "1") return;
      msg.dataset.hasActions = "1";

      const isUser = isUserMsg(msg);
      const isLastUser = isUser && msg === lastUserEl;
      const isLastBot = !isUser && msg === lastBotEl;

      const wrap = document.createElement("div");
      wrap.className = "msg-actions";

      const copyBtn = makeIconBtn(SVG_ICONS.copy, "Copy");
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(getText(msg));
          copyBtn.innerHTML = SVG_ICONS.check;
          copyBtn.classList.add("active-good");
          setTimeout(() => {
            copyBtn.innerHTML = SVG_ICONS.copy;
            copyBtn.classList.remove("active-good");
          }, 1400);
        } catch {}
      };
      wrap.appendChild(copyBtn);

      if (isUser) {
        if (isLastUser) {
          const editBtn = makeIconBtn(SVG_ICONS.edit, "Edit prompt", "somi-edit-btn");
          editBtn.onclick = () => {
            if (msg.querySelector(".edit-inline-wrap")) return;
            msg.classList.add("show-actions");
            const oldText = getText(msg);
            const editor = document.createElement("div");
            editor.className = "edit-inline-wrap";
            const ta = document.createElement("textarea");
            ta.value = oldText;
            const btnRow = document.createElement("div");
            btnRow.className = "edit-inline-actions";
            const saveBtn = document.createElement("button");
            saveBtn.type = "button";
            saveBtn.innerText = "Save & Regenerate";
            const cancelBtn = document.createElement("button");
            cancelBtn.type = "button";
            cancelBtn.innerText = "Cancel";

            cancelBtn.onclick = () => {
              msg.classList.remove("show-actions");
              editor.remove();
            };

            saveBtn.onclick = async () => {
              const newPrompt = ta.value.trim();
              if (!newPrompt) return;
              saveBtn.disabled = true;
              saveBtn.innerText = "Updating...";
              const targetBot = findFollowingBot(collectMessages(), idx);
              const newResp = await regenerateReply(newPrompt, "");
              msg.classList.remove("show-actions");
              msg.innerText = newPrompt;
              delete msg.dataset.hasActions;
              if (targetBot && newResp) {
                targetBot.innerText = newResp;
                delete targetBot.dataset.hasActions;
              }
              refreshActions();
            };

            btnRow.appendChild(saveBtn);
            btnRow.appendChild(cancelBtn);
            editor.appendChild(ta);
            editor.appendChild(btnRow);
            msg.appendChild(editor);
            ta.focus();
          };
          wrap.appendChild(editBtn);
        }
      } else {
        const goodBtn = makeIconBtn(SVG_ICONS.good, "Good response");
        goodBtn.onclick = async () => {
          const pTxt = findPrecedingPrompt(collectMessages(), idx);
          await fetch("/v1/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              rating: "good",
              prompt: pTxt,
              response: getText(msg),
              session_id: getSessionId()
            })
          });
          goodBtn.classList.add("active-good");
          badBtn.classList.remove("active-bad");
        };
        wrap.appendChild(goodBtn);

        const badBtn = makeIconBtn(SVG_ICONS.bad, "Bad response");
        badBtn.onclick = () => {
          if (msg.querySelector(".bad-box")) return;
          msg.classList.add("show-actions");
          badBtn.classList.add("active-bad");
          goodBtn.classList.remove("active-good");
          const box = document.createElement("div");
          box.className = "bad-box";
          box.innerHTML =
            '<select>' +
            '<option value="Galat jaankari">Galat jaankari</option>' +
            '<option value="Adhoora jawab">Adhoora jawab</option>' +
            '<option value="Repeat ho gaya">Repeat ho gaya</option>' +
            '<option value="Galat language / code">Galat language / code</option>' +
            '<option value="Samajh nahi aaya">Samajh nahi aaya</option>' +
            '</select>' +
            '<input placeholder="Aur kya galat tha? (optional)">' +
            '<button type="button">Send + Fix Karo</button>';

          box.querySelector("button").onclick = async () => {
            const sel = box.querySelector("select").value;
            const extra = box.querySelector("input").value.trim();
            const reason = extra ? (sel + " | " + extra) : sel;
            const pTxt = findPrecedingPrompt(collectMessages(), idx);
            await fetch("/v1/feedback", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                rating: "bad",
                reason: reason,
                prompt: pTxt,
                response: getText(msg),
                session_id: getSessionId(),
                retry: true
              })
            });
            box.innerHTML = "<small>Feedback mil gaya, sahi karke dobara bana raha hoon...</small>";
            const fixed = await regenerateReply(pTxt, reason);
            msg.classList.remove("show-actions");
            if (fixed) {
              msg.innerText = fixed;
            }
            delete msg.dataset.hasActions;
            refreshActions();
          };
          msg.appendChild(box);
        };
        wrap.appendChild(badBtn);

        if (isLastBot) {
          const resetBtn = makeIconBtn(SVG_ICONS.reset, "Reset / Regenerate response", "somi-reset-btn");
          resetBtn.onclick = async () => {
            resetBtn.classList.add("is-loading");
            const pTxt = findPrecedingPrompt(collectMessages(), idx);
            const fresh = await regenerateReply(pTxt, "");
            resetBtn.classList.remove("is-loading");
            if (fresh) {
              msg.innerText = fresh;
            }
            delete msg.dataset.hasActions;
            refreshActions();
          };
          wrap.appendChild(resetBtn);
        }

        const shareBtn = makeIconBtn(SVG_ICONS.export, "Send & Export note link");
        shareBtn.onclick = async () => {
          const pTxt = findPrecedingPrompt(collectMessages(), idx);
          const res = await fetch("/v1/share", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              prompt: pTxt,
              response: getText(msg),
              session_id: getSessionId()
            })
          });
          const data = await res.json();
          if (data.share_url) {
            const link = window.location.origin + data.share_url;
            try { await navigator.clipboard.writeText(link); } catch {}
            shareBtn.innerHTML = SVG_ICONS.check;
            shareBtn.classList.add("active-good");
            let pill = msg.querySelector(".share-note-pill");
            if (!pill) {
              pill = document.createElement("div");
              pill.className = "share-note-pill";
              msg.appendChild(pill);
            }
            pill.innerHTML = '<a href="' + data.share_url + '" target="_blank" rel="noopener">Open Note ↗</a>';
            window.open(link, "_blank");
            setTimeout(() => {
              shareBtn.innerHTML = SVG_ICONS.export;
              shareBtn.classList.remove("active-good");
            }, 1800);
          }
        };
        wrap.appendChild(shareBtn);
      }
      msg.appendChild(wrap);
    });
  }

  const obs = new MutationObserver(() => refreshActions());
  if (document.body) {
    obs.observe(document.body, { childList: true, subtree: true });
    refreshActions();
  } else {
    window.addEventListener("DOMContentLoaded", () => {
      obs.observe(document.body, { childList: true, subtree: true });
      refreshActions();
    });
  }
  setInterval(refreshActions, 1000);
})();
