import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const outputDir = path.join(__dirname, "outputs", "regex_crf_results");
const outputPath = path.join(outputDir, "regex_crf_results.xlsx");

const regexRows = [
  ["EMAIL", 0.9847, 0.9694, 0.9770],
  ["PHONE_NUMBER", 0.2153, 0.4976, 0.3005],
  ["STREET_ADDRESS", 0.0110, 0.1110, 0.0200],
  ["COORDINATES", 0.0123, 0.2493, 0.0235],
  ["ACCOUNT_NUMBER", 0.1789, 0.6753, 0.2829],
  ["BANK_ACCOUNT_NUMBER", 0.0026, 0.1327, 0.0052],
  ["CREDIT_CARD_NUMBER", 0.2838, 0.8055, 0.4197],
  ["CREDIT_CARD_CVV", 0.0560, 0.9984, 0.1061],
  ["PIN_NUMBER", 0.0182, 0.9780, 0.0357],
  ["PASSPORT_NUMBER", 0.0102, 0.9823, 0.0202],
  ["DRIVER_LICENSE_NUMBER", 0.0470, 0.7033, 0.0881],
  ["CUSTOMER_ID", 0.0022, 0.3110, 0.0044],
  ["EMPLOYEE_ID", 0.0035, 0.5118, 0.0069],
  ["ID_CARD_NUMBER", 0.0978, 0.9970, 0.1781],
];

const crfRows = [
  ["IBAN", 0.0859, 0.8683, 0.1563],
  ["SWIFT_CODE", 0.1297, 0.9862, 0.2293],
  ["ROUTING_NUMBER", 0.0880, 0.9728, 0.1613],
  ["API_KEY", 0.0111, 0.2838, 0.0213],
  ["TAX_NUMBER", 0.0437, 0.1915, 0.0712],
  ["PASSWORD", 0.4644, 0.0264, 0.0500],
  ["SSN", 0.1977, 0.2236, 0.2099],
  ["IPV4", 0.7560, 0.9548, 0.8438],
  ["IPV6", 0.9794, 0.9680, 0.9737],
];

const workbook = Workbook.create();

function buildSheet(name, rows) {
  const sheet = workbook.worksheets.add(name);
  const values = [["Label", "Precision", "Recall", "F1"], ...rows];
  sheet.getRange(`A1:D${values.length}`).values = values;

  sheet.getRange("A1:D1").format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF" },
  };

  sheet.getRange(`B2:D${values.length}`).format.numberFormat = "0.0000";
  sheet.getRange(`A1:D${values.length}`).format = {
    verticalAlignment: "center",
  };

  sheet.getRange(`A1:D${values.length}`).format.borders = {
    top: { style: "thin", color: "#D9E2F3" },
    bottom: { style: "thin", color: "#D9E2F3" },
    left: { style: "thin", color: "#D9E2F3" },
    right: { style: "thin", color: "#D9E2F3" },
    insideHorizontal: { style: "thin", color: "#D9E2F3" },
    insideVertical: { style: "thin", color: "#D9E2F3" },
  };

  sheet.getRange(`A2:A${values.length}`).format.font = { bold: true };
  sheet.freezePanes.freezeRows(1);
  sheet.getRange(`A1:D${values.length}`).format.autofitColumns();
  return sheet;
}

const regexSheet = buildSheet("REGEX results", regexRows);
const crfSheet = buildSheet("CRF results", crfRows);

await fs.mkdir(outputDir, { recursive: true });
const regexPreview = await workbook.render({
  sheetName: regexSheet.name,
  autoCrop: "all",
  scale: 1,
  format: "png",
});
await fs.writeFile(
  path.join(outputDir, "regex_results_preview.png"),
  new Uint8Array(await regexPreview.arrayBuffer()),
);

const crfPreview = await workbook.render({
  sheetName: crfSheet.name,
  autoCrop: "all",
  scale: 1,
  format: "png",
});
await fs.writeFile(
  path.join(outputDir, "crf_results_preview.png"),
  new Uint8Array(await crfPreview.arrayBuffer()),
);

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);

console.log(outputPath);
