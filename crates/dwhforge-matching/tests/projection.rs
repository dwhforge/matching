use anyhow::Result;
use dwhforge_matching::*;
use std::collections::BTreeMap;

fn record(id: &str, text: &str) -> Record {
    Record { id: id.into(), fields: BTreeMap::from([("text".into(), FieldValue::Text(text.into()))]) }
}

/// Geometry intentionally makes the wrong candidate closer before training.
/// The first coordinate distinguishes the class; the second is a nuisance.
/// The suffix is unseen in validation, and is ignored only by this test encoder.
struct Geometry { calls: usize, rows: usize }
impl Embedder for Geometry {
    fn encode(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls += 1;
        self.rows += texts.len();
        texts.iter().map(|t| {
            let label = t.split_whitespace().nth(1).unwrap_or("");
            match label {
                "query" => Ok(vec![0.4, 0.9165151]),
                "positive" => Ok(vec![0.4, -0.9165151]),
                "negative" => Ok(vec![-0.4, 0.9165151]),
                _ => anyhow::bail!("unexpected fixture text"),
            }
        }).collect()
    }
}
fn examples(group: &str) -> Vec<Example> {
    let l = record(&format!("{group}-left"), &format!("query {group}"));
    vec![
        Example { group: group.into(), left: l.clone(), right: record(&format!("{group}-p"), &format!("positive {group}")), expected: Decision::Match },
        Example { group: group.into(), left: l, right: record(&format!("{group}-n"), &format!("negative {group}")), expected: Decision::Reject },
    ]
}

#[test]
fn learns_metric_and_rejects_leakage() {
    let train = [examples("train-a"), examples("train-b")].concat();
    let validation = [examples("validation-a"), examples("validation-b")].concat();
    let cfg = ProjectionConfig { encoder_id: "geometry".into(), rank: 2, epochs: 200, learning_rate: 0.1, margin: 6.0, regularization: 0.001, min_groups: 2 };
    let mut encoder = Geometry { calls: 0, rows: 0 };
    let (model, report) = train_projection(&cfg, &train, &validation, None, &mut encoder).unwrap();
    assert!(report.activated);
    assert_eq!((report.baseline_correct, report.candidate_correct, report.total), (0, 2, 2));
    let model = model.unwrap();
    let holdout = examples("unseen");
    let q = encoder.encode(&[holdout[0].left.retrieval_text()]).unwrap();
    let r = encoder.encode(&holdout.iter().map(|e| e.right.retrieval_text()).collect::<Vec<_>>()).unwrap();
    let q = model.encode("geometry", &q[0]).unwrap();
    let d = |v: &[f32]| q.iter().zip(model.encode("geometry", v).unwrap()).map(|(a,b)| (*a-b).powi(2)).sum::<f32>();
    assert!(d(&r[0]) < d(&r[1]));
    assert!(train_projection(&cfg, &train, &train, None, &mut encoder).is_err());
}

#[test]
fn index_reuses_right_embeddings() {
    let ctx: MatchingContext = serde_json::from_str(include_str!("../../../fixtures/economic.json")).unwrap();
    let state = MappingState::new(ctx).unwrap();
    let pairs = examples("index");
    let mut encoder = Geometry { calls: 0, rows: 0 };
    let index = CandidateIndex::build(pairs.iter().map(|e| e.right.clone()).collect(), Some(("geometry", &mut encoder))).unwrap();
    for _ in 0..3 { index.search(&state, &pairs[0].left, 2, Some(("geometry", &mut encoder)),None).unwrap(); }
    assert_eq!((encoder.calls, encoder.rows), (4, 5));
}
