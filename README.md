# Ruth Eneyi Ikwu — portfolio and blog

The portfolio keeps its existing design. Eleventy builds Markdown articles into static pages for **https://eneyi.github.io/**. No database is required. A small browser script arranges the blog cards into a masonry grid; without JavaScript, they fall back to a regular grid.

## Preview locally

Use Node.js 22 or later:

```sh
npm ci
npm run dev
```

Open http://localhost:8766/. To see unpublished drafts instead, stop the server and run `npm run preview:drafts`. To generate the public site, run `npm run build`; the result is in `_site/`. Preview the built site, not the source folder.

## Write a post

1. Copy `site/posts/my-first-post.md` to another `.md` file in the same folder, such as `evaluating-recommendations.md`. The filename becomes the URL: `/blog/evaluating-recommendations/`.
2. Set the title, description, date (`YYYY-MM-DD`), topic, and `image` (a local path such as `/assets/images/my-cover.jpg` or a full HTTPS URL) in the metadata at the top. Keep `draft: true` while writing.
3. Write the body in Markdown. Headings, links, lists, tables, fenced code blocks and images are supported. Put images in `site/assets/images/` and reference them as `/assets/images/filename.png`, with descriptive alt text.
4. Preview using `npm run preview:drafts`.
5. Set `draft: false`, choose a date no later than today, and commit to `main`. The post will appear automatically on the blog after a successful deployment.

You can create and edit these files directly in the GitHub website. This is a Markdown publishing workflow, not a browser-based CMS. Drafts are excluded from the published site, but their source is visible if the repository is public. Future-dated articles are excluded until a build runs on or after their date; there is no scheduled publishing job.

The Medium article remains an external link. No existing article has been copied or invented as a new publication. The sample post is unpublished.

## Publish on GitHub Pages

1. Add these project files to the `eneyi/eneyi.github.io` repository on `main`, including `.github/workflows/pages.yml` and `package-lock.json`. Do not upload `node_modules` or `_site`.
2. In the repository, open **Settings → Pages → Build and deployment → Source**, and select **GitHub Actions**.
3. Push a commit to `main`, or run **Publish portfolio and blog** from the Actions tab.
4. Wait for the build and deploy jobs to succeed. The public site will be available at https://eneyi.github.io/.

The workflow and links target the root GitHub Pages site, not a repository subdirectory. If you change the domain, update canonical URLs in `index.html` and `site/_includes/base.njk`.

## Edit the site

- `index.html`: portfolio content.
- `site/blog.njk`: article listing and Medium link.
- `site/_includes/`: shared blog layout and article layout.
- `site/assets/style.css`: shared design for portfolio and blog.
- `site/posts/`: Markdown articles.

Publishing reference: https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages

## Dependency check

The production site contains only static HTML and CSS. At setup, `npm audit` reported 9 development-dependency advisories (5 high, 4 moderate), rooted in `braces` and `sprintf-js`; it offered no compatible fixed upgrade. These concern build/preview tooling, which is not uploaded to GitHub Pages. Use trusted repository content and keep the preview server local. Recheck upstream fixes before upgrading; do not apply the suggested downgrade to Eleventy 0.6.0.

Blog cards use a responsive masonry layout (three columns on desktop, two on tablets, one on phones). Cover images retain their original proportions. Posts without an image use the included Good Robots AI cover. External Medium article metadata lives in `site/_data/externalArticles.json`.
