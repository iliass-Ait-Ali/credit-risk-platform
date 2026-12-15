import { describe, expect, it } from "vitest";
import { firstName, grouped, initials, mad, madExact, parseWhole, rate } from "./money";
import {
  ageOn,
  isEmpty,
  toE164,
  validateFinancial,
  validateLoan,
  validatePersonal,
  type FinancialDraft,
  type PersonalDraft,
} from "./validation";

const TODAY = new Date(2026, 9, 7);

const personal: PersonalDraft = {
  fullName: "Youssef Amrani",
  birthDate: "1992-05-14",
  cin: "AB123456",
  countryCode: "+212",
  phone: "6 12 34 56 78",
  email: "youssef.amrani@email.com",
};

const financial: FinancialDraft = {
  employmentStatus: "Salaried Employee",
  jobTitle: "Engineer",
  monthlyIncome: "18,000",
  additionalIncome: "0",
  employerName: "Tech Solutions SARL",
  employmentYears: "4",
  maritalStatus: "Single",
  dependents: "1",
};

describe("money", () => {
  it("formats whole and exact amounts from centimes", () => {
    expect(mad(20_000_000)).toBe("200,000 MAD");
    expect(madExact(429_878)).toBe("4,298.78 MAD");
    expect(madExact(5)).toBe("0.05 MAD");
    expect(grouped(1500000)).toBe("1,500,000");
  });
  it("parses typed amounts", () => {
    expect(parseWhole("200,000")).toBe(200000);
    expect(parseWhole("200 000 MAD")).toBe(200000);
    expect(parseWhole("abc")).toBeNaN();
  });
  it("formats rates and names", () => {
    expect(rate(1050)).toBe("10.5 %");
    expect(rate(1255)).toBe("12.55 %");
    expect(firstName("Youssef Amrani")).toBe("Youssef");
    expect(initials("Youssef Amrani")).toBe("YA");
    expect(initials("Cher")).toBe("C");
  });
});

describe("validation", () => {
  it("accepts the mockup applicant", () => {
    expect(isEmpty(validatePersonal(personal, TODAY))).toBe(true);
    expect(isEmpty(validateFinancial(financial))).toBe(true);
  });
  it("computes age on the birthday boundary", () => {
    expect(ageOn("2008-10-07", TODAY)).toBe(18);
    expect(ageOn("2008-10-08", TODAY)).toBe(17);
    expect(ageOn("2026-02-31", TODAY)).toBeNull();
    expect(ageOn("", TODAY)).toBeNull();
  });
  it("rejects minors and impossible dates", () => {
    expect(validatePersonal({ ...personal, birthDate: "2015-01-01" }, TODAY).birthDate).toMatch(/18/);
    expect(validatePersonal({ ...personal, birthDate: "1850-01-01" }, TODAY).birthDate).toBeTruthy();
  });
  it("checks CIN, phone and email formats", () => {
    const bad = validatePersonal(
      { ...personal, cin: "12", phone: "0412345678", email: "nope" },
      TODAY,
    );
    expect(Object.keys(bad).sort()).toEqual(["cin", "email", "phone"]);
    expect(validatePersonal({ ...personal, cin: "a123456" }, TODAY).cin).toBeUndefined();
    expect(validatePersonal({ ...personal, phone: "06 12 34 56 78" }, TODAY).phone).toBeUndefined();
  });
  it("normalises phone numbers to E.164", () => {
    expect(toE164("+212", "6 12 34 56 78")).toBe("+212612345678");
    expect(toE164("+212", "06 12 34 56 78")).toBe("+212612345678");
  });
  it("requires every financial field except additional income", () => {
    const empty = validateFinancial({
      ...financial, employmentStatus: "", jobTitle: "", monthlyIncome: "", employerName: "",
      employmentYears: "", maritalStatus: "", dependents: "",
    });
    expect(Object.keys(empty).length).toBe(7);
    expect(validateFinancial({ ...financial, additionalIncome: "" })).toEqual({});
    expect(validateFinancial({ ...financial, additionalIncome: "-5" }).additionalIncome).toBeTruthy();
    expect(validateFinancial({ ...financial, monthlyIncome: "9999999" }).monthlyIncome).toBeTruthy();
  });
  it("keeps loan choices inside the product limits", () => {
    const limits = { min: 10_000, max: 500_000, terms: [12, 24, 36, 48, 60] };
    expect(isEmpty(validateLoan({ purpose: "Personal Loan", amount: 200_000, termMonths: 60 }, limits))).toBe(true);
    expect(validateLoan({ purpose: "Personal Loan", amount: 5_000, termMonths: 60 }, limits).amount).toBeTruthy();
    expect(validateLoan({ purpose: "Personal Loan", amount: 200_000, termMonths: 7 }, limits).termMonths).toBeTruthy();
    expect(validateLoan({ purpose: "", amount: 200_000, termMonths: 12 }, limits).purpose).toBeTruthy();
  });
});
