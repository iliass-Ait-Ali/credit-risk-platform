import { ArrowRight, Car, ChevronRight, CircleCheck, FileText, House } from "lucide-react";
import { Link } from "react-router-dom";
import { HeroArt } from "../HeroArt";
import { Button } from "../ui";

const PRODUCTS = [
  { purpose: "Personal Loan", title: "Personal Loans", sub: "For your plans", icon: <FileText size={30} /> },
  { purpose: "Auto Loan", title: "Auto Loans", sub: "Get on the road", icon: <Car size={30} /> },
  { purpose: "Home Improvement", title: "Home Improvement", sub: "Build a better home", icon: <House size={30} /> },
];

const PERKS = ["Simple application", "Fast decision", "Competitive rates", "100% online"];

const STEPS = [
  ["Tell us about you", "Four short steps: who you are, what you earn, and what you need."],
  ["Get a decision", "Your income is checked against the repayment, then your application is scored."],
  ["Sign and repay", "Review your offer, sign it online and follow your repayments in one place."],
];

export function Home() {
  return (
    <div className="page home">
      <section className="hero">
        <div className="hero-copy">
          <h1>Your next opportunity starts here</h1>
          <p>Fast, simple and transparent loan decisions for individuals and small businesses.</p>
          <Button to="/apply" size="lg" iconAfter={<ArrowRight size={20} />}>
            Apply for a Loan
          </Button>
        </div>
        <div className="hero-media">
          <HeroArt />
          <ul className="perks">
            {PERKS.map((perk) => (
              <li key={perk}>
                <CircleCheck size={26} fill="var(--green)" stroke="#fff" />
                {perk}
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="product-grid" aria-label="Loan products">
        {PRODUCTS.map((product) => (
          <Link key={product.title} to={`/apply?purpose=${encodeURIComponent(product.purpose)}`} className="product-card">
            <span className="product-icon">{product.icon}</span>
            <span className="product-text">
              <strong>{product.title}</strong>
              <span>{product.sub}</span>
            </span>
            <ChevronRight size={22} />
          </Link>
        ))}
      </section>

      <section className="how">
        <h2>How it works</h2>
        <ol>
          {STEPS.map(([title, text], index) => (
            <li key={title}>
              <span className="how-num">{index + 1}</span>
              <h3>{title}</h3>
              <p>{text}</p>
            </li>
          ))}
        </ol>
        <p className="how-note">
          <strong>How we decide.</strong> Every application is first checked against written
          eligibility and affordability rules: your repayment may not exceed 40% of your income.
          If it passes, a statistical risk model prices the offer. The model never declines an
          application on its own: the riskiest cases go to a person.
        </p>
      </section>
    </div>
  );
}
