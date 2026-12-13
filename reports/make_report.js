const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, ImageRun, AlignmentType, LevelFormat, BorderStyle,
} = require("docx");

const ROOT = process.argv[2];
const FONT = "Arial";
const p = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: [new TextRun({ text, font: FONT, size: 22, ...(opts.run || {}) })] });
const rich = (runs) => new Paragraph({ spacing: { after: 120 }, children: runs.map(([t, b]) => new TextRun({ text: t, bold: !!b, font: FONT, size: 22 })) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const bullet = (runs) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 60 },
  children: (typeof runs === "string" ? [[runs]] : runs).map(([t, b]) => new TextRun({ text: t, bold: !!b, font: FONT, size: 22 })) });

// ---- backtest table
const csv = fs.readFileSync(path.join(ROOT, "reports/backtest_results.csv"), "utf8").trim().split(/\r?\n/).slice(1);
const parse = (line) => { const m = line.match(/^("[^"]*"|[^,]*),([^,]*),(.*)$/); return [m[1].replace(/"/g, ""), m[2], ...m[3].split(",").map(Number)]; };
const rows = csv.map(parse);
const label = { "lgbm_all_features": "LightGBM, all columns", "lgbm_no_market_index": "LightGBM, no market_index", "lanes_plus_market (final)": "Lanes + market (final)" };
const testLabel = (t) => ({ "time 2025-05..2025-07": "Test May-Jun", "time 2025-07..2025-09": "Test Jul-Aug", "time 2025-09..2025-11": "Test Sep-Oct" })[t] || "Unseen cities, Sep-Oct";
const widths = [2700, 2700, 1300, 1300, 1360];
const cell = (text, w, head = false, bold = false) => new TableCell({
  width: { size: w, type: WidthType.DXA },
  shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: "064A56" } : undefined,
  margins: { top: 60, bottom: 60, left: 100, right: 100 },
  children: [new Paragraph({ alignment: head || w > 2000 ? AlignmentType.LEFT : AlignmentType.RIGHT,
    children: [new TextRun({ text, font: FONT, size: 19, bold: head || bold, color: head ? "FFFFFF" : "222222" })] })],
});
const header = new TableRow({ tableHeader: true, children: ["Test window", "Model", "MAE ($)", "MAPE (%)", "Bias (%)"].map((t, i) => cell(t, widths[i], true)) });
const body = rows.map((r) => {
  const fin = r[1].includes("final");
  return new TableRow({ children: [testLabel(r[0]), label[r[1]], r[2].toFixed(1), r[3].toFixed(2), r[5].toFixed(2)].map((t, i) => cell(t, widths[i], false, fin)) });
});
// mean over time folds
const models = Object.keys(label);
const means = models.map((m) => {
  const rs = rows.filter((r) => r[1] === m && r[0].startsWith("time"));
  const avg = (k) => rs.reduce((s, r) => s + r[k], 0) / rs.length;
  return new TableRow({ children: ["Mean of 3 time folds", label[m], avg(2).toFixed(1), avg(3).toFixed(2), avg(5).toFixed(2)].map((t, i) => cell(t, widths[i], false, true)) });
});
const table = new Table({ width: { size: 9360, type: WidthType.DXA }, columnWidths: widths, rows: [header, ...body, ...means] });

const chart = fs.readFileSync(path.join(ROOT, "scorer_results/candidate_december.png"));

const doc = new Document({
  creator: "Sam Verma",
  title: "Freight Rate Prediction - Spotter ML Engineer Assessment",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true, color: "064A56" }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "064A56" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1440, right: 1440 } } },
    children: [
      new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Freight Rate Prediction")] }),
      new Paragraph({ spacing: { after: 240 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "9DAFB3", space: 6 } },
        children: [new TextRun({ text: "Spotter Machine Learning Engineer assessment  |  Sam Verma", font: FONT, size: 22, color: "455A60" })] }),

      h1("Summary"),
      p("The labelled data covers January to October 2025 and the 12,000 loads to predict cover November and December, so this is a forecasting problem, not a random-sample one. I validated it that way: every model was trained only on earlier dates and scored on the two months after. The final model splits each rate into a lane price (LightGBM on geography, distance, equipment, weight and quote_signal) and a daily market level (a linear model on market_index, a time trend, position in the quarter and day of week). Over three walk-forward folds it averaged $51 mean absolute error (2.2% MAPE), against $67 (2.9%) for LightGBM on all columns."),

      h1("What the data showed"),
      bullet([["Time split is built in. ", true], ["train-test.csv runs 2025-01-01 to 2025-10-31; validation.csv runs 2025-11-01 to 2025-12-31. No date in validation was seen in training."]]),
      bullet([["8 cities in validation never appear in training ", true], ["(Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego), touching 1,447 of the 12,000 loads. So the model uses coordinates, never city names."]]),
      bullet([["market_index is one value per day plus small noise. ", true], ["Averaged per day it has a 0.70 correlation with the daily rate level, but the mapping drifts: an index of 0.90 meant cheaper freight in January than in September. A tree model given the raw index memorises the spring relationship and under-prices the autumn (-3.1% bias in the Sep-Oct fold)."]]),
      bullet([["Rates rise toward each quarter end ", true], ["and reset when the next quarter starts (visible at the end of March, June and September), with a small mid-week peak."]]),
      bullet([["quote_signal is weak but real: ", true], ["removing it raised error, so it stays in."]]),

      h1("Data-quality issues and fixes"),
      bullet([["Corrupted rates (1.4%). ", true], ["About 680 labels sit at 0.2-0.45x or 1.7-5x the market price for their lane, spread evenly across dates, lanes and equipment, so no feature can predict them. I drop rate-per-mile outside $0.80-$6.00 (536 rows), fit the model, drop rows more than ~1.5x off its prediction (141 more), and refit."]]),
      bullet([["Negative weights (292 train, 145 validation). ", true], ["Values mirror the positive range exactly (-5,000 to -47,500 lb against 5,000 to 47,500), so they are sign errors; I take the absolute value."]]),
      bullet([["Missing weight (300 / 165). ", true], ["Filled with the training median, with a missing-flag feature."]]),
      bullet([["Missing market_index (374 / 249). ", true], ["Not needed per row: the model uses the daily average, which exists for every date."]]),
      bullet([["Distance vs straight-line miles. ", true], ["Road distance runs about 1.18x great-circle with a 70-mile floor on very short lanes; the ratio is kept as a feature rather than treated as an error."]]),

      h1("Split and validation approach"),
      p("Random K-fold would leak: loads on the same day share the market level, so a random split lets the model read tomorrow's market off today's neighbours and reports error that cannot be reached on November-December. Instead:"),
      bullet([["Walk-forward folds with a two-month horizon, ", true], ["matching the real task: train before May / test May-Jun, train before Jul / test Jul-Aug, train before Sep / test Sep-Oct."]]),
      bullet([["Unseen-city test: ", true], ["8 cities removed from training entirely, and the model scored only on Sep-Oct loads that touch them, copying the 8 new cities in validation."]]),
      bullet([["Same clean rows for every model. ", true], ["Corrupted labels are flagged once and removed from both training and scoring, so the comparison is fair."]]),
      p("All three models below were run through the same folds. MAE and MAPE are on posted_rate in dollars; bias is mean signed percentage error (negative means under-predicting)."),
      table,
      p("", { spacing: { after: 60 } }),
      p("The final model is best on average and in two of three folds, and its bias stays within about 1%. In the most recent fold the plain no-market-index model did better; I kept the two-part model because it was steadier across folds, and a single fold is too thin to switch on. Final predictions are trained on all January-October data."),

      h1("Fixed December prediction chart"),
      p("Produced by the provided score.py. The inputs are fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb); only the date changes. The file has no coordinates, market_index or quote_signal, so the model reads coordinates from the city table in the data, uses that day's average market_index from validation.csv, and sets quote_signal to its training median."),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: chart, transformation: { width: 620, height: 289 } })] }),
      p("The rate moves between about $810 and $832 ($2.25-2.31 per mile): a mid-week peak each week and a gentle climb into the quarter and year end, in line with the market index rising through December."),

      h1("Reproduce"),
      p("pip install -r requirements.txt, then python backtest.py (validation table), python predict.py (both prediction files), and python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv.", { run: { font: "Consolas", size: 19 } }),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(path.join(ROOT, "reports/Sam_Verma_Freight_Rate_Report.docx"), buf); console.log("written"); });
