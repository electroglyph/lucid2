import { Link } from "react-router";

export default function How() {
  return (
    <section className="container pb-12">
      <h2 className="text-[26px] font-bold">How a study works</h2>
      <p className="mt-3 max-w-[70ch]">
        Each trial starts from the original weights. Lucid2 tests a steering edit
        and ranks it by the share of evaluation responses containing the expected
        phrases. The journal lets you resume search or replay a specific trial.
      </p>
      <Link to="/docs/how-it-works">Read about the S³ method</Link>
    </section>
  );
}
