import {
  Children,
  isValidElement,
  useEffect,
  useState,
  type ComponentType,
  type ReactElement,
  type ReactNode,
} from "react";
import { Link, NavLink, useParams } from "react-router";
import type { MDXComponents } from "mdx/types";
import "katex/dist/katex.min.css";
import { CodeBlock } from "./Quickstart.tsx";
import { toLang } from "./highlight.tsx";
import { REPO_URL } from "./content.ts";

type DocModule = {
  default: ComponentType<{ components?: MDXComponents }>;
  frontmatter: { title: string; description?: string };
};

const modules = import.meta.glob<DocModule>("./docs/*.mdx", { eager: true });

const NAV: { heading: string; pages: { slug: string; title: string; to?: string }[] }[] = [
  {
    heading: "Start here",
    pages: [
      { slug: "index", title: "Overview" },
      { slug: "getting-started", title: "Getting Started" },
      { slug: "tutorial", title: "Python Tutorial" },
      { slug: "how-it-works", title: "How It Works" },
      { slug: "showcase", title: "Upstream Models", to: "/models" },
      { slug: "benchmarks", title: "Upstream Benchmarks", to: "/benchmarks" },
    ],
  },
  {
    heading: "Guides",
    pages: [
      { slug: "search", title: "Search & Selection" },
      { slug: "projection", title: "Projection & Diagnostics" },
      { slug: "export", title: "Export & Recovery" },
      { slug: "formats-and-baking", title: "Architecture & Formats" },
      { slug: "kernels", title: "Inference Kernels" },
      { slug: "multi-gpu-and-large-models", title: "Memory & Large Models" },
      { slug: "publishing", title: "Publish to Hugging Face" },
      { slug: "extending", title: "Extending Lucid2" },
    ],
  },
  {
    heading: "Model notes",
    pages: [
      { slug: "gigachat4", title: "GigaChat 4" },
    ],
  },
  {
    heading: "Reference",
    pages: [
      { slug: "cli", title: "CLI Reference" },
      { slug: "configuration", title: "Configuration" },
    ],
  },
];

const pathFor = (p: { slug: string; to?: string }) =>
  p.to ?? (p.slug === "index" ? "/docs" : `/docs/${p.slug}`);

const ORDER = NAV.flatMap((s) => s.pages).filter((p) => !p.to);

function resolveHref(href: string) {
  if (!href.startsWith("/")) return href;
  if (href === "/showcase") return "/models";
  if (href === "/benchmarks") return "/benchmarks";
  return `/docs${href}`;
}

function DocLink({ href = "", children }: { href?: string; children?: ReactNode }) {
  if (href.startsWith("/")) return <Link to={resolveHref(href)}>{children}</Link>;
  return <a href={href}>{children}</a>;
}

function Pre({ children }: { children?: ReactNode }) {
  const code = isValidElement(children)
    ? (children as ReactElement<{ className?: string; children?: ReactNode }>)
    : null;
  const text = String(code?.props.children ?? "").replace(/\n$/, "");
  const lang = /language-(\w+)/.exec(code?.props.className ?? "")?.[1];
  return <CodeBlock code={text} lang={toLang(lang)} />;
}

function CodeTabs({ tabs, children }: { tabs: string; children?: ReactNode }) {
  const labels = JSON.parse(tabs) as string[];
  const blocks = Children.toArray(children);
  const [active, setActive] = useState(0);
  return (
    <div className="doc-tabs">
      <div role="tablist" className="tabs">
        {labels.map((label, i) => (
          <button
            key={label}
            role="tab"
            type="button"
            aria-selected={i === active}
            onClick={() => setActive(i)}
            className="tab"
          >
            {label}
          </button>
        ))}
      </div>
      <div role="tabpanel" className="panel rounded-t-none border-t-0">
        {blocks[active]}
      </div>
    </div>
  );
}

function Cards({ children }: { children?: ReactNode }) {
  return <div className="doc-cards">{children}</div>;
}

function Card({
  title,
  href,
  children,
}: {
  title: string;
  href: string;
  children?: ReactNode;
}) {
  return (
    <Link to={resolveHref(href)} className="doc-card">
      <strong>{title}</strong>
      <span>{children}</span>
    </Link>
  );
}

function Callout({ title, children }: { title?: string; children?: ReactNode }) {
  return (
    <div className="doc-callout">
      {title && <strong>{title}</strong>}
      {children}
    </div>
  );
}

const components = {
  a: DocLink,
  pre: Pre,
  table: (props: { children?: ReactNode }) => (
    <div className="panel doc-table">
      <div className="overflow-x-auto">
        <table className="table table-striped">{props.children}</table>
      </div>
    </div>
  ),
  CodeTabs,
  Cards,
  Card,
  Callout,
} as MDXComponents;

function Sidebar() {
  return (
    <nav aria-label="Documentation" className="doc-nav">
      {NAV.map((section) => (
        <div key={section.heading}>
          <h2>{section.heading}</h2>
          <ul>
            {section.pages.map((p) => (
              <li key={p.slug}>
                <NavLink to={pathFor(p)} end>
                  {p.title}
                </NavLink>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}

export default function Docs() {
  const { slug = "index" } = useParams();
  const mod = modules[`./docs/${slug}.mdx`];
  const index = ORDER.findIndex((p) => p.slug === slug);
  const prev = index > 0 ? ORDER[index - 1] : undefined;
  const next = index >= 0 ? ORDER[index + 1] : undefined;

  useEffect(() => {
    if (mod) document.title = `${mod.frontmatter.title} - Lucid2 docs`;
    return () => {
      document.title = "Lucid2 - abliteration toolkit for open-weights LLMs";
    };
  }, [mod]);

  return (
    <div className="container grid gap-x-10 gap-y-6 pb-20 pt-9 md:grid-cols-[220px_minmax(0,1fr)]">
      <Sidebar />

      <article className="min-w-0">
        {!mod ? (
          <>
            <h1 className="text-[34px] font-bold">Page not found</h1>
            <p className="mt-4">
              There is no docs page at this address.{" "}
              <Link to="/docs">Go to the docs overview</Link>.
            </p>
          </>
        ) : (
          <>
            <header className="border-b border-rule pb-5">
              <h1 className="text-[34px] font-bold">{mod.frontmatter.title}</h1>
              {mod.frontmatter.description && (
                <p className="mt-2 text-[19px] text-muted">
                  {mod.frontmatter.description}
                </p>
              )}
            </header>
            <div className="prose">
              <mod.default components={components} />
            </div>

            <nav aria-label="More pages" className="doc-pager">
              {prev ? (
                <Link to={pathFor(prev)} className="btn">
                  Previous: {prev.title}
                </Link>
              ) : (
                <span />
              )}
              {next && (
                <Link to={pathFor(next)} className="btn">
                  Next: {next.title}
                </Link>
              )}
            </nav>
            <p className="mt-6 text-[14.5px] text-muted">
              <a href={`${REPO_URL}/blob/main/docs/src/docs/${slug}.mdx`}>
                Edit this page on GitHub
              </a>
            </p>
          </>
        )}
      </article>
    </div>
  );
}
