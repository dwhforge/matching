//! Conservative extraction of a single explicitly unit-qualified quantity.
//! This is not a general numerical/attribute parser. Ambiguous expressions abstain.
use serde::{Deserialize, Serialize};
use crate::Decision;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum QuantityDimension { Volume, Mass, Length }

/// Exact decimal in SI-derived base units: coefficient * 10^exponent.
/// Coefficient is a string to preserve precision in JavaScript consumers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedQuantity {
    pub coefficient: String,
    pub exponent: i32,
    pub unit: String,
}

fn unit(s: &str) -> Option<(QuantityDimension, i32, &'static str)> {
    use QuantityDimension::*;
    // Case-sensitive SI prefixes; explicitly supported RU/EN spellings only.
    Some(match s {
        "µL" | "μL" | "uL" | "µl" | "μl" | "ul" | "мкл" => (Volume,-6,"L"),
        "mL" | "ml" | "мл" => (Volume,-3,"L"),
        "L" | "l" | "л" => (Volume,0,"L"),
        "µg" | "μg" | "ug" | "мкг" => (Mass,-6,"g"),
        "mg" | "мг" => (Mass,-3,"g"),
        "g" | "г" => (Mass,0,"g"),
        "kg" | "кг" => (Mass,3,"g"),
        "µm" | "μm" | "um" | "мкм" => (Length,-6,"m"),
        "mm" | "мм" => (Length,-3,"m"),
        "cm" | "см" => (Length,-2,"m"),
        "m" | "м" => (Length,0,"m"),
        _ => return None,
    })
}
fn decimal(raw: &str, power: i32, base: &str) -> Option<NormalizedQuantity> {
    let parts: Vec<_> = raw.split(['.', ',']).collect();
    if parts.len()>2 || parts.iter().any(|p|p.is_empty() || !p.bytes().all(|b|b.is_ascii_digit())) {return None}
    let fraction=parts.get(1).copied().unwrap_or("");
    // 1,000 is ambiguous between decimal comma and thousands grouping.
    if raw.contains(',') && fraction.len()==3 && parts[0].trim_start_matches('0')!="" {return None}
    let combined=format!("{}{fraction}",parts[0]);
    if combined.len()>38 {return None}
    let digits=combined.trim_start_matches('0');
    if digits.is_empty(){return Some(NormalizedQuantity{coefficient:"0".into(),exponent:0,unit:base.into()})}
    let trimmed=digits.trim_end_matches('0');
    Some(NormalizedQuantity{coefficient:trimmed.into(),exponent:power-fraction.len() as i32+(digits.len()-trimmed.len()) as i32,unit:base.into()})
}

fn context_ambiguous(before:&str, after:&str)->bool {
    let b=before.trim_end(); let a=after.trim_start();
    let last=b.chars().next_back(); let first=a.chars().next();
    let unsafe_char=|c:char| matches!(c,'-'|'−'|'–'|'—'|'+'|'±'|'/'|'×'|'~'|'≈'|'<'|'>'|'='|'≤'|'≥'|'%'|'.'|','|'\''|'’'|'^'|'⁄');
    if last.is_some_and(|c|unsafe_char(c)||c.is_numeric())||first.is_some_and(|c|unsafe_char(c)||c.is_numeric()){return true}
    let bword=b.split_whitespace().next_back().unwrap_or("").to_lowercase();
    let aword=a.split_whitespace().next().unwrap_or("").to_lowercase();
    matches!(bword.as_str(),"x"|"х"|"to"|"до"|"от"|"about"|"approx"|"approximately"|"около"|"примерно"|"max"|"min"|"up"|"least") ||
        matches!(aword.as_str(),"x"|"х"|"to"|"до"|"per"|"на"|"max"|"min")
}

/// Find exactly one occurrence of the requested dimension. Missing, repeated,
/// compound, range, approximate, scientific notation and ambiguous decimals abstain.
/// In free text, an occurrence is only a syntactic candidate for that aspect;
/// the host plan must explicitly select this operator where that assumption holds.
pub fn extract_quantity(input: &str, dimension: QuantityDimension) -> Option<NormalizedQuantity> {
    let cs:Vec<_>=input.char_indices().collect(); let len=cs.len(); let mut i=0; let mut found=None;
    let offset=|j:usize|if j==len{input.len()}else{cs[j].0};
    while i<len {
        if !cs[i].1.is_ascii_digit(){i+=1;continue}
        let start=i;
        while i<len && (cs[i].1.is_ascii_digit() || matches!(cs[i].1,'.'|',')){i+=1}
        let number_end=i;
        while i<len && cs[i].1.is_whitespace(){i+=1}
        let unit_start=i;
        while i<len && cs[i].1.is_alphabetic(){i+=1}
        let Some((dim,power,base))=unit(&input[offset(unit_start)..offset(i)]) else {continue};
        if dim!=dimension {continue}
        // Reject identifier-embedded numbers, scientific notation, grouped numbers.
        if start>0 && (cs[start-1].1.is_alphanumeric()||cs[start-1].1=='_'){return None}
        if context_ambiguous(&input[..offset(start)],&input[offset(i)..]) {return None}
        let q=decimal(&input[offset(start)..offset(number_end)],power,base)?;
        if found.is_some(){return None} found=Some(q);
    }
    found
}

pub fn quantity_decision(a: Option<&NormalizedQuantity>,b: Option<&NormalizedQuantity>)->Decision {
    match (a,b){(Some(a),Some(b)) if a==b=>Decision::Match,(Some(a),Some(b)) if a.unit==b.unit=>Decision::Reject,_=>Decision::Review}
}

#[cfg(test)] mod tests {
    use super::*;
    #[test]fn exact_units_and_decimal(){let q=|s|extract_quantity(s,QuantityDimension::Volume);assert_eq!(q("100 µL"),q("0.1 mL"));assert_eq!(q("100мкл"),q("0,1 мл"));assert_eq!(q("1000 μL"),q("1 mL"));assert_ne!(q("100 µL"),q("1000 µL"));assert!(q("100 µL").is_some());}
    #[test]fn abstain_on_unsupported_syntax(){for s in ["100", "100 mg", "100-200 µL", "100 to 200 µL", "1 000 µL", "1,000 µL", "2 x 100 µL", "100 µL/second", "X100µL", "1e3 µL", "~100 µL", "100 µL and 200 µL", "100 µL ± 1 µL", "100 ML"]{assert!(extract_quantity(s,QuantityDimension::Volume).is_none(),"{s}");}}
    #[test]fn no_cross_dimension_reject(){let a=extract_quantity("100 µL",QuantityDimension::Volume);let b=extract_quantity("100 mg",QuantityDimension::Volume);assert_eq!(quantity_decision(a.as_ref(),b.as_ref()),Decision::Review);}
}
