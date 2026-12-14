let spans = [];

function updateQueryFields() {
    document.getElementById("query").innerText = DATA.query;

    const descEl = document.getElementById("query_desc");
    const narrEl = document.getElementById("query_narr");

    if (DATA.query_desc !== undefined) {
        if (descEl) descEl.innerText = DATA.query_desc;
        if (narrEl) narrEl.innerText = DATA.query_narr;
    } else {

        if (descEl) descEl.innerText = "";
        if (narrEl) narrEl.innerText = "";
    }
}

function jumpQID() {
    const qid = document.getElementById("qid_input").value;

    fetch("/start_from_qid", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({qid: qid,
            user: window.USER
        })
    })
    .then(res => res.json())
    .then(res => {
        if (res.error) {
            alert(res.error);
            return;
        }

        Object.assign(DATA, res.data);

        updateQueryFields();
        document.getElementById("doc").innerText = DATA.doc;
        
        document.getElementById("progress_done").innerText = res.done;
        document.getElementById("progress_total").innerText = res.total;

        spans = [];
        renderSpans();
        renderDocument();
    });
}


function getSelectionOffsets() {
    const selection = window.getSelection();
    if (!selection.rangeCount) return null;

    const text = selection.toString();
    if (!text.length) return null;

    const range = selection.getRangeAt(0);
    const docEl = document.getElementById("doc");

    const preRange = range.cloneRange();
    preRange.selectNodeContents(docEl);
    preRange.setEnd(range.startContainer, range.startOffset);

    const start = preRange.toString().length;
    const end = start + text.length;

    return { text, start, end };
}

function addSpan(label) {
    const sel = getSelectionOffsets();
    if (!sel) {
        alert("No text selected");
        return;
    }

    // spans.push(sel);
    spans.push({
        ...sel,
        label: label
    });
    renderSpans();
    renderDocument();  

    window.getSelection().removeAllRanges(); // clear selection
}

function renderSpans() {
    const container = document.getElementById("spans");
    container.innerHTML = "";

    spans.forEach((s, i) => {
        const div = document.createElement("div");
        div.className = "span-item";

        const text = document.createElement("span");
        //text.innerText = `${i+1}. [${s.start}, ${s.end}] → ${s.text}`;
        text.innerText = `${i+1}. (${s.label}) [${s.start}, ${s.end}] → ${s.text}`;

        const btn = document.createElement("button");
        btn.innerText = "❌";
        btn.style.marginLeft = "10px";
        btn.onclick = () => deleteSpan(i);

        div.appendChild(text);
        div.appendChild(btn);
        container.appendChild(div);
    });
}

function submitData() {
    if (spans.length === 0) {
        const confirmSubmit = confirm("No spans selected. Are you sure you want to submit?");

        if (!confirmSubmit) {
            return; // user chose NO → stop
        }
        // ✔ user chose YES → continue
    }

    const payload = {
        user: window.USER,   // added this
        qid: DATA.qid,
        docid: DATA.docid,
        query: DATA.query,
        spans: spans
    };
    fetch("/submit", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(res => {

        if (res.status === "done") {
            alert("All annotations completed!");
            return;
        }

        // update DATA
        Object.assign(DATA, res.data);
        
        // update UI
        updateQueryFields();
        document.getElementById("doc").innerText = DATA.doc;

        // update remaining
        // document.getElementById("remaining_count").innerText = res.remaining;

        document.getElementById("progress_done").innerText = res.done;
        document.getElementById("progress_total").innerText = res.total;
        
        // reset spans
        spans = [];
        renderSpans();
        renderDocument();
    });
}
function normalizeSpans(spans, textLength) {
    return spans.map(s => {
        let start = Math.max(0, Math.min(s.start, textLength));
        let end   = Math.max(0, Math.min(s.end,   textLength));

        if (end < start) [start, end] = [end, start];

        // return { start, end, text: s.text };
        return {
            start,
            end,
            text: s.text,
            label: s.label
        };
    });
}
/*
function mergeSpans(spans) {
    if (spans.length === 0) return [];

    const sorted = [...spans].sort((a, b) => a.start - b.start);
    const merged = [{ ...sorted[0] }];

    for (let i = 1; i < sorted.length; i++) {
        const prev = merged[merged.length - 1];
        const curr = sorted[i];

        // 🔥 strict overlap only
        if (curr.start < prev.end) {
            prev.end = Math.max(prev.end, curr.end);
        } else {
            merged.push({ ...curr });
        }
    }
    return merged;
}*/

function mergeSpans(spans) {
    return [...spans].sort((a, b) => a.start - b.start);
}

function renderDocument() {
    const text = DATA.doc;

    // 🔥 normalize first
    const normalized = normalizeSpans(spans, text.length);
    // const merged = mergeSpans(normalized);
    const merged = [...normalized].sort((a, b) => a.start - b.start);

    let result = "";
    let last = 0;

    for (let span of merged) {
        result += highlightSearchAndEscape(text.slice(last, span.start));
        const cls =
            span.label === "definitely_relevant"
                ? "highlight-definitely"
                : "highlight-possibly";

        // result += `<span class="${cls}">`
        //result += `<span class="highlight">` +
        //          escapeHTML(text.slice(span.start, span.end)) +
        //          `</span>`;
        result += `<span class="${cls}">` +
          highlightSearchAndEscape(text.slice(span.start, span.end)) +
          `</span>`;
        
        last = span.end;
    }

    result += highlightSearchAndEscape(text.slice(last));

    document.getElementById("doc").innerHTML = result;
}


function escapeHTML(str) {
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}

function highlightSearchAndEscape(str) {
    let escaped = escapeHTML(str);
    if (typeof searchQuery !== 'undefined' && searchQuery.trim() !== "") {
        // Escape regex special characters in search query
        const safeQuery = escapeHTML(searchQuery).replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
        const regex = new RegExp(`(${safeQuery})`, 'gi');
        escaped = escaped.replace(regex, '<span class="search-highlight">$1</span>');
    }
    return escaped;
}

function deleteSpan(idx) {
    spans.splice(idx, 1);
    renderSpans();
    renderDocument();   
}

function clearSpans() {
    spans = [];
    renderSpans();
    renderDocument();  
}