"""Customer-facing lending logic for the CrediFlow portal.

Three layers, kept apart on purpose:

- :mod:`pricing` - loan arithmetic (annuity, schedule, indicative rate);
- :mod:`policy` - written eligibility and affordability rules;
- :mod:`form_model` - a risk model trained only on what the application form
  actually collects.

**Every decision made here is simulated.** The platform is trained on the public
Home Credit dataset, is not connected to a lender, bureau or payment rail, and
moves no money.
"""
