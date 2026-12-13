// Gradio ChatInterface per-bubble actions:
// Prompts: Copy (all) + Edit (last prompt)
// Responses: Copy, Good, Bad + Reason -> Fix Response, Reset, Send / Export (/share/<id>)
(function () {
  function getSessionId() {
    let s = localStorage.getItem("somi_session");
    if (!s) {
      s = "sess_" + Date.now();
      localStorage.setItem("somi_session", s);
    }
    return s;
  }

  function isUserMsg(el) {
    return el.classList.contains("user") || Boolean(el.closest(".user"));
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

  function refreshActions() {
    const messages = [...document.querySelectorAll(".message")];
    if (!messages.length) return;

    const userMsgs = messages.filter(isUserMsg);
    const lastUserEl = userMsgs.length ? userMsgs[userMsgs.length - 1] : null;

    // Ensure Edit button appears only on the latest user bubble
    messages.forEach(m => {
      const existingEdit = m.querySelector(".somi-edit-btn");
      if (existingEdit && m !== lastUserEl) {
        existingEdit.remove();
      }
    });

    messages.forEach((msg, idx) => {
      if (msg.dataset.hasActions === "1") return;
      msg.dataset.hasActions = "1";

      const isUser = isUserMsg(msg);
      const isLastUser = isUser && msg === lastUserEl;

      const wrap = document.createElement("div");
      wrap.className = "msg-actions";

      // 1. COPY (every prompt and every response)
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.innerText = "Copy";
      copyBtn.onclick = async () => {
        try {
          await navigator.clipboard.writeText(getText(msg));
          copyBtn.innerText = "Copied!";
          setTimeout(() => { copyBtn.innerText = "Copy"; }, 1500);
        } catch {}
      };
      wrap.appendChild(copyBtn);

      if (isUser) {
        // 2. EDIT (last prompt only)
        if (isLastUser) {
          const editBtn = document.createElement("button");
          editBtn.type = "button";
          editBtn.className = "somi-edit-btn";
          editBtn.innerText = "Edit";
          editBtn.onclick = () => {
            if (msg.querySelector(".edit-inline-wrap")) return;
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
              editor.remove();
            };

            saveBtn.onclick = async () => {
              const newPrompt = ta.value.trim();
              if (!newPrompt) return;
              saveBtn.disabled = true;
              saveBtn.innerText = "Regenerating...";
              const targetBot = findFollowingBot([...document.querySelectorAll(".message")], idx);
              const newResp = await regenerateReply(newPrompt, "");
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
        // Response actions: Good, Bad (+reason + fix), Reset, Send / Export
        const goodBtn = document.createElement("button");
        goodBtn.type = "button";
        goodBtn.innerText = "Good";
        goodBtn.onclick = async () => {
          const pTxt = findPrecedingPrompt([...document.querySelectorAll(".message")], idx);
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
          goodBtn.innerText = "Thanks!";
          goodBtn.classList.add("active");
        };
        wrap.appendChild(goodBtn);

        const badBtn = document.createElement("button");
        badBtn.type = "button";
        badBtn.innerText = "Bad";
        badBtn.onclick = () => {
          if (msg.querySelector(".bad-box")) return;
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
            const allNow = [...document.querySelectorAll(".message")];
            const pTxt = findPrecedingPrompt(allNow, idx);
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
            if (fixed) {
              msg.innerText = fixed;
            }
            delete msg.dataset.hasActions;
            refreshActions();
          };
          msg.appendChild(box);
        };
        wrap.appendChild(badBtn);

        const resetBtn = document.createElement("button");
        resetBtn.type = "button";
        resetBtn.innerText = "Reset";
        resetBtn.onclick = async () => {
          resetBtn.innerText = "Generating...";
          const allNow = [...document.querySelectorAll(".message")];
          const pTxt = findPrecedingPrompt(allNow, idx);
          const fresh = await regenerateReply(pTxt, "");
          if (fresh) {
            msg.innerText = fresh;
          }
          delete msg.dataset.hasActions;
          refreshActions();
        };
        wrap.appendChild(resetBtn);

        const shareBtn = document.createElement("button");
        shareBtn.type = "button";
        shareBtn.innerText = "Send / Export";
        shareBtn.onclick = async () => {
          const allNow = [...document.querySelectorAll(".message")];
          const pTxt = findPrecedingPrompt(allNow, idx);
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
            shareBtn.innerText = "Link Copied!";
            let pill = msg.querySelector(".share-note-pill");
            if (!pill) {
              pill = document.createElement("div");
              pill.className = "share-note-pill";
              msg.appendChild(pill);
            }
            pill.innerHTML = 'Note Link: <a href="' + data.share_url + '" target="_blank" rel="noopener">' + link + "</a>";
            window.open(link, "_blank");
            setTimeout(() => { shareBtn.innerText = "Send / Export"; }, 2000);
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
  } else {
    window.addEventListener("DOMContentLoaded", () => {
      obs.observe(document.body, { childList: true, subtree: true });
      refreshActions();
    });
  }
  setInterval(refreshActions, 1000);
})();
