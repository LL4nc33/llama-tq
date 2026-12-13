<script lang="ts">
	import ExternalLink from '@lucide/svelte/icons/external-link';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import { APP_NAME } from '#lib/constants/app.constants.ts';
	import { serverStore } from '#lib/stores/index.ts';

	// release version from the release workflow (empty for a build from source); build_info is "b<build>-<commit>"
	const release = $derived(serverStore.props?.version ?? '');
	const build = $derived.by(() => {
		const info = serverStore.props?.build_info ?? '';
		const m = info.match(/^b(\d+)-(\w+)$/);

		return m ? `build ${m[1]}, commit ${m[2]}` : info;
	});

	const LINKS = [
		{
			href: 'https://github.com/LL4nc33/llama-tq',
			label: 'llama-tq',
			note: 'this fork: TurboQuant KV cache, LoRA fine-tuning on quantized models, tensor split without P2P'
		},
		{
			href: 'https://github.com/ggml-org/llama.cpp',
			label: 'llama.cpp',
			note: 'the upstream project this server and its chat app (Llama Chat) come from'
		}
	];
</script>

<div class="space-y-6 text-body-sm">
	<SettingsGroup title={APP_NAME}>
		<p class="text-muted-foreground">
			A fork of llama.cpp for consumer GPUs: TurboQuant KV cache types, LoRA fine-tuning on
			quantized models and tensor split without P2P, with CUDA, Vulkan and the CPU. The server and
			this chat app come from upstream llama.cpp.
		</p>

		<p class="text-muted-foreground">
			The look of this app (colours, type, motion, settings layout) is llama-tq's own and
			experimental: feedback is welcome in the issues.
		</p>

		{#if serverStore.props}
			<p class="text-muted-foreground">
				Version: <code>{release || 'development build'}</code>{#if build}
					&nbsp;({build}){/if}
			</p>
		{/if}
	</SettingsGroup>

	<SettingsGroup title="Source code">
		{#each LINKS as link (link.href)}
			<div>
				<a
					class="inline-flex items-center gap-1 font-medium underline-offset-4 hover:underline"
					href={link.href}
					rel="noopener noreferrer"
					target="_blank"
				>
					{link.label}
					<ExternalLink class="size-3.5" />
				</a>

				<p class="text-muted-foreground">{link.note}</p>
			</div>
		{/each}
	</SettingsGroup>

	<SettingsGroup title="License">
		<p class="text-muted-foreground">
			MIT License, Copyright (c) 2023-2026 The ggml authors. llama-tq is distributed under the same
			license.
		</p>

		<a
			class="inline-flex items-center gap-1 underline-offset-4 hover:underline"
			href="https://github.com/LL4nc33/llama-tq/blob/main/LICENSE"
			rel="noopener noreferrer"
			target="_blank"
		>
			Full license text
			<ExternalLink class="size-3.5" />
		</a>
	</SettingsGroup>
</div>
