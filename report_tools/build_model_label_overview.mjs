import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const crf5Path = path.join(
  __dirname,
  "..",
  "crf",
  "linux_supercomputer",
  "resultater_hpc",
  "02_150k_rows_23_labels",
  "crf5_training_run_meta.json",
);

const svmPath = path.join(
  __dirname,
  "..",
  "svm",
  "results",
  "svm_hybrid_hpc_20260511_132650",
  "svm_training_run_meta.json",
);

const outputDir = path.join(__dirname, "outputs", "model_label_overview");
const markdownPath = path.join(outputDir, "model_label_overview.md");
const csvPath = path.join(outputDir, "model_label_overview.csv");

const regexReport = {
  EMAIL: { precision: 0.9847, recall: 0.9694, f1: 0.9770 },
  PHONE_NUMBER: { precision: 0.2153, recall: 0.4976, f1: 0.3005 },
  STREET_ADDRESS: { precision: 0.0110, recall: 0.1110, f1: 0.0200 },
  COORDINATES: { precision: 0.0123, recall: 0.2493, f1: 0.0235 },
  ACCOUNT_NUMBER: { precision: 0.1789, recall: 0.6753, f1: 0.2829 },
  BANK_ACCOUNT_NUMBER: { precision: 0.0026, recall: 0.1327, f1: 0.0052 },
  CREDIT_CARD_NUMBER: { precision: 0.2838, recall: 0.8055, f1: 0.4197 },
  CREDIT_CARD_CVV: { precision: 0.0560, recall: 0.9984, f1: 0.1061 },
  PIN_NUMBER: { precision: 0.0182, recall: 0.9780, f1: 0.0357 },
  PASSPORT_NUMBER: { precision: 0.0102, recall: 0.9823, f1: 0.0202 },
  DRIVER_LICENSE_NUMBER: { precision: 0.0470, recall: 0.7033, f1: 0.0881 },
  CUSTOMER_ID: { precision: 0.0022, recall: 0.3110, f1: 0.0044 },
  EMPLOYEE_ID: { precision: 0.0035, recall: 0.5118, f1: 0.0069 },
  ID_CARD_NUMBER: { precision: 0.0978, recall: 0.9970, f1: 0.1781 },
};

const crfReport = {
  IBAN: { precision: 0.0859, recall: 0.8683, f1: 0.1563 },
  SWIFT_CODE: { precision: 0.1297, recall: 0.9862, f1: 0.2293 },
  ROUTING_NUMBER: { precision: 0.0880, recall: 0.9728, f1: 0.1613 },
  API_KEY: { precision: 0.0111, recall: 0.2838, f1: 0.0213 },
  TAX_NUMBER: { precision: 0.0437, recall: 0.1915, f1: 0.0712 },
  PASSWORD: { precision: 0.4644, recall: 0.0264, f1: 0.0500 },
  SSN: { precision: 0.1977, recall: 0.2236, f1: 0.2099 },
  IPV4: { precision: 0.7560, recall: 0.9548, f1: 0.8438 },
  IPV6: { precision: 0.9794, recall: 0.9680, f1: 0.9737 },
};

function weightedAggregateCrfLabels(perLabel) {
  const grouped = new Map();

  for (const [rawLabel, metrics] of Object.entries(perLabel)) {
    const [, baseLabel] = rawLabel.split("-", 2);
    if (!grouped.has(baseLabel)) {
      grouped.set(baseLabel, {
        precisionWeighted: 0,
        recallWeighted: 0,
        f1Weighted: 0,
        support: 0,
      });
    }

    const bucket = grouped.get(baseLabel);
    const support = metrics.support ?? 0;
    bucket.precisionWeighted += metrics.precision * support;
    bucket.recallWeighted += metrics.recall * support;
    bucket.f1Weighted += metrics.f1 * support;
    bucket.support += support;
  }

  const result = {};
  for (const [label, bucket] of grouped.entries()) {
    result[label] = {
      precision: bucket.support ? bucket.precisionWeighted / bucket.support : null,
      recall: bucket.support ? bucket.recallWeighted / bucket.support : null,
      f1: bucket.support ? bucket.f1Weighted / bucket.support : null,
      support: bucket.support,
    };
  }
  return result;
}

function normalizeSvmLabels(labels) {
  const normalized = {};
  for (const [label, metrics] of Object.entries(labels)) {
    const mappedLabel = label === "SOCIAL_SECURITY_NUMBER" ? "SSN" : label;
    normalized[mappedLabel] = metrics;
  }
  return normalized;
}

function fmt(value) {
  return value == null ? "" : Number(value).toFixed(4);
}

function bestModel(row) {
  const candidates = [
    ["REGEX", row.regex_f1],
    ["CRF", row.crf_f1],
    ["CRF5", row.crf5_f1],
    ["SVM", row.svm_f1],
  ].filter(([, value]) => value != null);

  if (!candidates.length) return "";
  candidates.sort((a, b) => b[1] - a[1]);
  return candidates[0][0];
}

const crf5Raw = JSON.parse(await fs.readFile(crf5Path, "utf8"));
const svmRaw = JSON.parse(await fs.readFile(svmPath, "utf8"));

const crf5Labels = weightedAggregateCrfLabels(crf5Raw.test_summary.token.per_label);
const svmLabels = normalizeSvmLabels(svmRaw.test_summary.labels);

const allLabels = Array.from(
  new Set([
    ...Object.keys(regexReport),
    ...Object.keys(crfReport),
    ...Object.keys(crf5Labels),
    ...Object.keys(svmLabels),
  ]),
).sort();

const rows = allLabels.map((label) => {
  const regex = regexReport[label];
  const crf = crfReport[label];
  const crf5 = crf5Labels[label];
  const svm = svmLabels[label];

  return {
    label,
    regex_precision: regex?.precision ?? null,
    regex_recall: regex?.recall ?? null,
    regex_f1: regex?.f1 ?? null,
    crf_precision: crf?.precision ?? null,
    crf_recall: crf?.recall ?? null,
    crf_f1: crf?.f1 ?? null,
    crf5_precision: crf5?.precision ?? null,
    crf5_recall: crf5?.recall ?? null,
    crf5_f1: crf5?.f1 ?? null,
    svm_precision: svm?.precision ?? null,
    svm_recall: svm?.recall ?? null,
    svm_f1: svm?.f1 ?? null,
  };
});

const rowsWithBest = rows.map((row) => ({ ...row, best_model: bestModel(row) }));

const markdownLines = [
  "# Model overview per label",
  "",
  "Note: `CRF5` is aggregated from `B-`/`I-` token metrics in `test_summary.token.per_label` using support-weighted averages. `SVM` uses `test_summary.labels`. `SSN` in SVM is mapped from `SOCIAL_SECURITY_NUMBER`.",
  "",
  "| Label | REGEX F1 | CRF F1 | CRF5 F1 | SVM F1 | Best |",
  "|---|---:|---:|---:|---:|---|",
  ...rowsWithBest.map(
    (row) =>
      `| ${row.label} | ${fmt(row.regex_f1)} | ${fmt(row.crf_f1)} | ${fmt(row.crf5_f1)} | ${fmt(row.svm_f1)} | ${row.best_model} |`,
  ),
];

const csvHeader = [
  "Label",
  "REGEX_Precision",
  "REGEX_Recall",
  "REGEX_F1",
  "CRF_Precision",
  "CRF_Recall",
  "CRF_F1",
  "CRF5_Precision",
  "CRF5_Recall",
  "CRF5_F1",
  "SVM_Precision",
  "SVM_Recall",
  "SVM_F1",
  "Best_Model",
];

const csvLines = [
  csvHeader.join(","),
  ...rowsWithBest.map((row) =>
    [
      row.label,
      fmt(row.regex_precision),
      fmt(row.regex_recall),
      fmt(row.regex_f1),
      fmt(row.crf_precision),
      fmt(row.crf_recall),
      fmt(row.crf_f1),
      fmt(row.crf5_precision),
      fmt(row.crf5_recall),
      fmt(row.crf5_f1),
      fmt(row.svm_precision),
      fmt(row.svm_recall),
      fmt(row.svm_f1),
      row.best_model,
    ].join(","),
  ),
];

await fs.mkdir(outputDir, { recursive: true });
await fs.writeFile(markdownPath, `${markdownLines.join("\n")}\n`, "utf8");
await fs.writeFile(csvPath, `${csvLines.join("\n")}\n`, "utf8");

const summary = {
  crf5_macro_f1_token_test: crf5Raw.test_summary.token.macro.f1,
  crf5_entity_f1_test: crf5Raw.test_summary.entity.f1,
  svm_macro_f1_test: svmRaw.test_summary.macro_f1,
  svm_accuracy_test: svmRaw.test_summary.accuracy,
  markdownPath,
  csvPath,
};

console.log(JSON.stringify(summary, null, 2));
