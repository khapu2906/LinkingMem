import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

export default withMermaid(defineConfig({
  title: 'LinkingMem',
  description: 'Graph-native RAG engine — Rust + Python, HNSW vector search + graph traversal + LLM reasoning',
  cleanUrls: true,
  lastUpdated: true,

  head: [
    ['link', { rel: 'icon', href: 'https://github.com/khapu2906/LinkingMem/blob/main/assets/logo.png?raw=true' }],
  ],

  themeConfig: {
    logo: 'https://github.com/khapu2906/LinkingMem/blob/main/assets/logo.png?raw=true',

    nav: [
      { text: 'Guide', link: '/SYSTEM_DESIGN' },
      { text: 'API Reference', link: '/API_REFERENCE' },
      { text: 'Plugin Interface', link: '/PLUGIN_INTERFACE' },
      { text: 'Deployment', link: '/DEPLOYMENT' },
      { text: 'Roadmap', link: '/plan/roadmap' },
      { text: 'Changelog', link: '/CHANGELOG' },
    ],

    sidebar: [
      {
        text: 'Overview',
        items: [
          { text: 'Introduction', link: '/' },
          { text: 'System Design', link: '/SYSTEM_DESIGN' },
          { text: 'Architecture', link: '/ARCHITECTURE' },
          { text: 'Algorithms', link: '/ALGORITHMS' },
          { text: 'Benchmarks', link: '/BENCHMARKS' },
        ],
      },
      {
        text: 'Reference',
        items: [
          { text: 'API Reference', link: '/API_REFERENCE' },
          { text: 'Plugin Interface', link: '/PLUGIN_INTERFACE' },
          { text: 'Deployment Guide', link: '/DEPLOYMENT' },
        ],
      },
      {
        text: 'Planning',
        items: [
          { text: 'Roadmap', link: '/plan/roadmap' },
          { text: 'Cluster Development', link: '/plan/cluster-development' },
          { text: 'Data Model — Fields & FKs', link: '/plan/data-model-fields-and-foreign-keys' },
        ],
      },
      {
        text: 'Project',
        items: [
          { text: 'Changelog', link: '/CHANGELOG' },
        ],
      },
    ],

    search: {
      provider: 'local',
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/khapu2906/LinkingMem' },
    ],

    editLink: {
      pattern: 'https://github.com/khapu2906/LinkingMem/edit/main/docs/:path',
      text: 'Edit this page on GitHub',
    },

    footer: {
      message: 'Released under the license in License.md',
      copyright: 'Copyright © LinkingMem contributors',
    },
  },
}))
