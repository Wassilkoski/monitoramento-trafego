# Privacidade visual e LGPD

## O que o monitor faz

- Processa o vídeo localmente no computador.
- Detecta rostos com YuNet e placas dentro das caixas dos veículos com um modelo
  YOLO local.
- Pixeliza somente as caixas detectadas, antes de exibir o frame e desenhar as
  marcações do monitor.
- Não lê o texto das placas, não reconhece a identidade de pessoas, não salva
  recortes e não grava um novo arquivo de vídeo.
- Mantém a proteção habilitada por padrão em `config.py`. Se os modelos não
  carregarem ou a inferência de privacidade falhar, o monitor interrompe a
  exibição em vez de continuar mostrando frames sem a proteção configurada.

## Limites

A máscara atua apenas na visualização do aplicativo. O arquivo original continua
inalterado; uma cópia ou compartilhamento desse arquivo ainda pode revelar
rostos e placas. A detecção automática também pode falhar em rostos pequenos,
oclusos, de perfil, em placas distantes ou em imagens borradas e noturnas. A
pixelização é uma salvaguarda técnica e não garante, sozinha, conformidade legal
ou anonimização irreversível.

Antes de usar ou divulgar gravações, valide a máscara em diferentes horários,
faixas, condições de luz e posições de veículos. Não publique o vídeo original
quando a finalidade exigir ocultação.

## Referência à LGPD

A Lei nº 13.709/2018 define dado pessoal como informação relacionada a pessoa
natural identificada ou identificável (art. 5º, I) e exige observar, entre
outros, finalidade, necessidade, segurança, prevenção e prestação de contas
(art. 6º). A lei não determina que todo vídeo de trânsito deva ser borrado em
qualquer contexto; a base legal, a finalidade, a transparência, a retenção e os
direitos dos titulares dependem do contexto concreto do controlador.

Este projeto reduz a exposição na tela, mas não substitui a avaliação da base
legal, aviso às pessoas filmadas, política de retenção, controle de acesso ou
eventual relatório de impacto. O reconhecimento facial para identificar alguém
não é implementado; o modelo aqui apenas localiza regiões de rosto para
pixelização.

## Modelos incluídos

Veja `models/privacy/THIRD_PARTY_MODELS.md` para origem e licenças dos pesos.

## Fontes oficiais consultadas

- [Lei nº 13.709/2018 (LGPD), texto compilado — Planalto](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm)
- [Guia da ANPD sobre legítimo interesse](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/materiais-educativos-e-publicacoes/guia_orientativo_hipoteses_legais_tratamento_de_dados_pessoais_legitimo_interesse)
- [Guia da ANPD sobre transparência e proteção de dados](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/materiais-educativos-e-publicacoes/guia-transparencia-e-protecao-de-dados.pdf)
