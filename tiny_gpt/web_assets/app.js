"use strict";

const form = document.querySelector("#generation-form");
const submit = document.querySelector("#submit");
const statusLabel = document.querySelector("#status");
const errorLabel = document.querySelector("#request-error");
const outputs = document.querySelector("#outputs");
const contextNote = document.querySelector("#context-note");
const number = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", {style: "percent", maximumFractionDigits: 2});

for (const id of ["temperature", "top_p"]) {
  const input = document.getElementById(id);
  input.addEventListener("input", () => {
    document.getElementById(id + "-value").value = Number(input.value).toFixed(2);
  });
}

form.temperature.addEventListener("input", () => {
  const greedy = Number(form.temperature.value) === 0;
  form.top_k.disabled = greedy;
  form.top_p.disabled = greedy;
});

function setRows(id, entries) {
  const list = document.getElementById(id);
  list.replaceChildren(...entries.map(([name, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = name;
    detail.textContent = value;
    row.append(term, detail);
    return row;
  }));
}

async function loadInfo() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error("Model information is unavailable.");
    const {architecture, pretraining, test_evaluation: test, instruction_validation: validation} = await response.json();
    document.querySelector("#parameter-count").textContent = (architecture.parameters / 1000000).toFixed(2) + "M";
    document.querySelector("#architecture").textContent = [
      architecture.layers + " layers", architecture.heads + " heads",
      architecture.context_tokens + "-token context", number.format(architecture.vocabulary) + "-token vocabulary",
    ].join(" · ");
    setRows("pretraining", [
      ["Tokens processed", number.format(pretraining.processed_tokens)],
      ["Best checkpoint step", number.format(pretraining.checkpoint_step)],
    ]);
    setRows("test-evaluation", [
      ["Test targets", number.format(test.targets)], ["Loss", test.loss.toFixed(3)],
      ["Perplexity", test.perplexity.toFixed(2)],
      ["Top-1 / top-5 accuracy", percent.format(test.top1_accuracy) + " / " + percent.format(test.top5_accuracy)],
    ]);
    setRows("instruction-validation", [
      ["Validation examples", number.format(validation.validation_examples)],
      ["Loss, pretrained → fine-tuned", validation.pretrained.loss.toFixed(3) + " → " + validation.fine_tuned.loss.toFixed(3)],
      ["Perplexity, pretrained → fine-tuned", validation.pretrained.perplexity.toFixed(2) + " → " + validation.fine_tuned.perplexity.toFixed(2)],
    ]);
  } catch {
    const error = document.querySelector("#info-error");
    error.textContent = "Model information is unavailable. Check the local server.";
    error.hidden = false;
  }
}

function renderResult(id, result) {
  const card = document.getElementById(id);
  const continuation = card.querySelector(".continuation");
  continuation.textContent = result.text.trim() ? result.text.trimStart() : "The model produced no visible text.";
  continuation.classList.toggle("empty", !result.text.trim());
  card.querySelector('[data-metric="latency"]').textContent = result.latency_ms.toFixed(1) + " ms";
  card.querySelector('[data-metric="tokens"]').textContent = number.format(result.token_count);
  card.querySelector('[data-metric="rate"]').textContent = result.tokens_per_second.toFixed(1);
}

function resetResults(message) {
  for (const card of outputs.querySelectorAll(".result")) {
    const continuation = card.querySelector(".continuation");
    continuation.textContent = message;
    continuation.classList.add("empty");
    card.querySelectorAll("[data-metric]").forEach(metric => { metric.textContent = "—"; });
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submit.disabled) return;
  const prompt = form.prompt.value.trim();
  errorLabel.hidden = true;
  if (!prompt) {
    errorLabel.textContent = "Enter a story excerpt to continue.";
    errorLabel.hidden = false;
    form.prompt.focus();
    return;
  }
  submit.disabled = true;
  submit.firstElementChild.textContent = "Generating…";
  statusLabel.textContent = "Generating";
  outputs.setAttribute("aria-busy", "true");
  contextNote.hidden = true;
  resetResults("Waiting for the model…");
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        prompt, temperature: Number(form.temperature.value), top_k: Number(form.top_k.value),
        top_p: Number(form.top_p.value), max_new_tokens: Number(form.max_new_tokens.value),
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = typeof payload.detail === "string" ? payload.detail : payload.detail?.[0]?.msg;
      throw new Error(detail || "Generation request failed.");
    }
    for (const [id, result] of Object.entries(payload.outputs)) renderResult(id, result);
    contextNote.hidden = !Object.values(payload.outputs).some(result => result.prompt_truncated);
    statusLabel.textContent = "Complete";
  } catch (error) {
    resetResults("Generation is unavailable for this request.");
    errorLabel.textContent = error instanceof TypeError ? "Could not reach the local server. Try again." : error.message;
    errorLabel.hidden = false;
    statusLabel.textContent = "Request failed";
  } finally {
    submit.disabled = false;
    submit.firstElementChild.textContent = "Generate both";
    outputs.setAttribute("aria-busy", "false");
  }
});

loadInfo();
