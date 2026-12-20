import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import mdx from "@mdx-js/rollup";
import remarkGfm from "remark-gfm";
import remarkFrontmatter from "remark-frontmatter";
import remarkMdxFrontmatter from "remark-mdx-frontmatter";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeSlug from "rehype-slug";

type Node = {
  type: string;
  meta?: string | null;
  children?: Node[];
  [key: string]: unknown;
};

const TAB = /tab="([^"]+)"/;

/**
 * Groups consecutive fenced code blocks that carry `tab="Label"` into one
 * <CodeTabs tabs='["Label", ...]'> element, as the upstream docs expect.
 */
function remarkCodeTabs() {
  const walk = (node: Node) => {
    if (!node.children) return;
    const out: Node[] = [];
    for (const child of node.children) {
      walk(child);
      const label = child.type === "code" ? TAB.exec(child.meta ?? "")?.[1] : undefined;
      const prev = out[out.length - 1];
      if (label && prev?.type === "mdxJsxFlowElement" && prev.name === "CodeTabs") {
        (prev.labels as string[]).push(label);
        prev.children!.push(child);
      } else if (label) {
        out.push({
          type: "mdxJsxFlowElement",
          name: "CodeTabs",
          labels: [label],
          attributes: [],
          children: [child],
        });
      } else {
        out.push(child);
      }
    }
    for (const n of out) {
      if (n.type === "mdxJsxFlowElement" && n.name === "CodeTabs") {
        n.attributes = [
          { type: "mdxJsxAttribute", name: "tabs", value: JSON.stringify(n.labels) },
        ];
      }
    }
    node.children = out;
  };
  return (tree: Node) => walk(tree);
}

/**
 * The upstream docs write display equations as `$$...$$` on one line, which
 * remark-math reads as inline. A paragraph holding only such an equation
 * becomes a display block.
 */
function remarkDisplayMath() {
  const walk = (node: Node) => {
    if (!node.children) return;
    node.children = node.children.map((child) => {
      walk(child);
      const only = child.children?.length === 1 ? child.children[0] : undefined;
      if (child.type !== "paragraph" || only?.type !== "inlineMath") return child;
      return {
        type: "math",
        value: only.value,
        data: {
          hName: "pre",
          hChildren: [
            {
              type: "element",
              tagName: "code",
              properties: { className: ["language-math", "math-display"] },
              children: [{ type: "text", value: only.value }],
            },
          ],
        },
      };
    });
  };
  return (tree: Node) => walk(tree);
}

export default defineConfig({
  base: "/lucid2/",
  plugins: [
    {
      enforce: "pre",
      ...mdx({
        remarkPlugins: [
          remarkGfm,
          remarkFrontmatter,
          remarkMdxFrontmatter,
          remarkMath,
          remarkDisplayMath,
          remarkCodeTabs,
        ],
        rehypePlugins: [rehypeSlug, rehypeKatex],
      }),
    },
    react(),
    tailwindcss(),
  ],
});
