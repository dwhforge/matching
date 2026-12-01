#[cfg(unix)]
#[test]
fn worker_exit_is_contained() {
    use dwhforge_matching::*;
    let request:ContextRequest=serde_json::from_str(include_str!("../../../fixtures/v03/bilingual-context-request.json")).unwrap();
    let mut worker=IsolatedKnowledgeProvider::new("/bin/sh".into(),vec!["-c".into(),"kill -ABRT $$".into()],std::time::Duration::from_secs(2)).unwrap();
    assert!(worker.propose_context(&request).unwrap_err().to_string().contains("worker failed"));
}
#[cfg(unix)]
#[test]
fn worker_timeout_is_contained() {
    use dwhforge_matching::*;
    let request:ContextRequest=serde_json::from_str(include_str!("../../../fixtures/v03/bilingual-context-request.json")).unwrap();
    let mut worker=IsolatedKnowledgeProvider::new("/bin/sh".into(),vec!["-c".into(),"exec sleep 30".into()],std::time::Duration::from_millis(100)).unwrap();
    assert!(worker.propose_context(&request).unwrap_err().to_string().contains("timeout"));
}
