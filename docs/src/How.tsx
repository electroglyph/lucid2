import { Link } from "react-router";

export default function How() {
  return (
    <section className="container pb-12">
      <h2 className="text-[26px] font-bold">How a study works</h2>
      <p className="mt-3 max-w-[70ch]">
        Each trial starts from the original weights. Lucid2 tests a steering edit
        and measures both phrase matches and changes to token probabilities on
        separate controls. Only edits below the KL limit can win. The journal lets you resume search or replay a specific trial.
      </p>
      <Link to="/docs/how-it-works">Read about the S³ method</Link>
    </section>
  );
}
