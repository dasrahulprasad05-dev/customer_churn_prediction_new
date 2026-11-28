const API_URL = ["localhost", "127.0.0.1", ""].includes(window.location.hostname)
  ? "http://127.0.0.1:8000" : "";

const fields = [
  { name: "tenure", label: "Tenure (months)", type: "number", min: 0, max: 72, value: 12 },
  { name: "Contract", label: "Contract", type: "select", options: ["Month-to-month", "One year", "Two year"] },
  { name: "MonthlyCharges", label: "Monthly charges ($)", type: "number", min: 0.01, max: 200, step: 0.01, value: 70 },
  { name: "InternetService", label: "Internet service", type: "select", options: ["DSL", "Fiber optic", "No"] },
  { name: "TechSupport", label: "Tech support", type: "select", options: ["Yes", "No", "No internet service"] },
  { name: "PaymentMethod", label: "Payment method", type: "select", options: ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"] },
  { name: "MultipleLines", label: "Multiple phone lines", type: "select", options: ["Yes", "No", "No phone service"] },
];

const form = document.getElementById("churnForm");
const fieldsBox = document.getElementById("formFields");
for (const field of fields) {
  const label = document.createElement("label");
  label.textContent = field.label;
  let input;
  if (field.type === "select") {
    input = document.createElement("select");
    for (const option of field.options) input.add(new Option(option, option));
  } else {
    input = document.createElement("input");
    input.type = "number";
    input.min = field.min;
    input.max = field.max;
    input.step = field.step || 1;
    input.value = field.value;
    input.required = true;
  }
  input.name = field.name;
  label.appendChild(input);
  fieldsBox.appendChild(label);
}

const internet = form.elements.InternetService;
const support = form.elements.TechSupport;
function syncSupport() {
  const noInternet = internet.value === "No";
  support.value = noInternet ? "No internet service" : (support.value === "No internet service" ? "No" : support.value);
  support.disabled = noInternet;
}
internet.addEventListener("change", syncSupport);
syncSupport();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const error = document.getElementById("errorText");
  const result = document.getElementById("result");
  const button = document.getElementById("submitBtn");
  error.textContent = "";
  error.classList.add("hidden");
  button.disabled = true;
  button.textContent = "Estimating…";
  const payload = {
    tenure: Number(form.elements.tenure.value),
    Contract: form.elements.Contract.value,
    MonthlyCharges: Number(form.elements.MonthlyCharges.value),
    InternetService: internet.value,
    TechSupport: support.value,
    PaymentMethod: form.elements.PaymentMethod.value,
    MultipleLines: form.elements.MultipleLines.value,
  };
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((item) => `${item.loc?.at(-1) ?? "input"}: ${item.msg}`).join("; ")
        : typeof data.detail === "string" ? data.detail : "Prediction failed. Check the submitted values.";
      throw new Error(detail);
    }
    const probability = Number(data.churn_probability) * 100;
    document.getElementById("probText").textContent = `${probability.toFixed(1)}%`;
    document.getElementById("meterFill").style.width = `${Math.min(100, Math.max(0, probability))}%`;
    const badge = document.getElementById("riskBadge");
    badge.textContent = `${data.risk_level} risk`;
    badge.className = `badge ${data.risk_level}`;
    document.getElementById("messageText").textContent = data.message;
    const flagsBox = document.getElementById("flagsBox");
    const flagsList = document.getElementById("flagsList");
    flagsList.replaceChildren();
    for (const flag of data.warning_flags || []) {
      const item = document.createElement("li");
      item.textContent = flag;
      flagsList.appendChild(item);
    }
    flagsBox.classList.toggle("hidden", !data.warning_flags?.length);
    result.classList.remove("hidden");
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    error.textContent = `${err.message} Make sure the backend is running at http://127.0.0.1:8000.`;
    error.classList.remove("hidden");
    result.classList.add("hidden");
  } finally {
    button.disabled = false;
    button.textContent = "Estimate churn";
  }
});
