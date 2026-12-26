# R22 NLG Incident Briefs

Model: `google/gemini-3.5-flash-lite`

| idx | tactic | prob | summary | #evidence | #actions | valid | attempts |
|---|---:|---|---:|---:|---:|:--:|---:|
| 248781 | execution | 0.3276 | Execution of the command prompt binary (cmd.exe) was detected on workstation5.theshire.local. This activity warrants investigation to determine if it represents unauthorized command execution. | 2 | 3 | yes | 1 |
| 286546 | execution | 0.8091 | Execution activity detected on workstation5.theshire.local involving StartMenuExperienceHost.exe. | 2 | 3 | yes | 1 |
| 186416 | execution | 0.5361 | An execution event was detected on workstation5.theshire.local involving svchost.exe. The process execution displays suspicious parameters or context requiring investigation. | 2 | 3 | yes | 1 |
| 325313 | execution | 0.9976 | Host workstation5.theshire.local executed the SharpView enumeration tool from the ProgramData directory. | 2 | 3 | yes | 1 |
| 40543 | persistence | 0.7001 | Host workstation5.theshire.local executed a suspicious command involving lsass.exe, indicating potential persistence or credential access activity. | 2 | 3 | yes | 1 |
| 43401 | persistence | 0.5063 | Host workstation5.theshire.local executed netsh.exe, which can be utilized by adversaries for persistence or network manipulation. | 2 | 3 | yes | 1 |
| 190897 | persistence | 0.9806 | A security event on workstation5.theshire.local detected suspicious execution involving mscorsvw.exe, indicating potential persistence mechanism abuse. | 3 | 3 | yes | 1 |
| 236528 | persistence | 0.9921 | Office helper executable sdxhelper.exe was executed on workstation5.theshire.local. This activity may be associated with persistence mechanisms leveraging Microsoft Office applications. | 3 | 3 | yes | 1 |
| 290037 | privilege-escalation | 0.5731 | Process execution detected for notepad.exe on workstation5.theshire.local with associated hashes. | 2 | 3 | yes | 1 |
| 202136 | privilege-escalation | 0.8662 | The built-in Windows event utility wevtutil.exe was executed on workstation5.theshire.local, which is frequently used by attackers to clear event logs and disrupt forensic investigations. | 1 | 3 | yes | 1 |
| 204931 | privilege-escalation | 0.7642 | A conhost.exe process was spawned by the Azure Guest Agent with specific command line arguments, potentially indicating a privilege escalation or execution attempt on workstation5.theshire.local. | 3 | 3 | yes | 2 |
| 47218 | privilege-escalation | 0.8676 | A process execution event shows cmd.exe invoked via cscript.exe to export Windows Firewall logs using wevtutil. This activity indicates potential defense evasion or reconnaissance. | 3 | 3 | yes | 1 |
| 1051 | defense-evasion | 0.6852 | An event log from host it001.shire.com shows suspicious process execution activity without a command-line argument, indicating potential defense evasion. | 2 | 3 | yes | 1 |
| 248343 | defense-evasion | 0.6852 | A security event was logged on workstation5.theshire.local involving process execution without an image or command line specified, potentially indicating defense evasion activity. | 2 | 3 | yes | 1 |
| 167048 | defense-evasion | 0.6852 | A security event was logged on host workstation5.theshire.local involving an empty command line and image parameter, indicating potential defense evasion activity. | 1 | 3 | yes | 2 |
| 198718 | defense-evasion | 0.9978 | An administrative utility, wevtutil.exe, was executed on workstation5.theshire.local to potentially clear event logs and evade detection. | 2 | 3 | yes | 1 |
| 254427 | credential-access | 0.7834 | Execution of MicrosoftEdge from a systemapps directory was observed on workstation5.theshire.local. | 2 | 3 | yes | 1 |
| 43678 | credential-access | 0.4875 | A potential credential access attempt was detected involving the Local Security Authority Subsystem Service (lsass.exe) on workstation5.theshire.local. | 2 | 3 | yes | 1 |
| 106419 | credential-access | 0.4542 | Suspicious execution of sppsvc.exe on workstation5.theshire.local. | 2 | 3 | yes | 1 |
| 258233 | credential-access | 0.5389 | A security event was logged on workstation5.theshire.local involving the Microsoft Edge content process execution. Although the tactic is categorized as credential-access, further investigation is required to determine potential abuse. | 2 | 3 | yes | 1 |
| 203204 | discovery | 0.4017 | A Windows Azure Guest Agent process executed on workstation5.theshire.local. This activity requires review to ensure no unauthorized system discovery occurred. | 1 | 3 | yes | 1 |
| 220768 | discovery | 0.5863 | Execution of net1.exe to query the local Administrators group was detected on workstation5.theshire.local, indicating potential reconnaissance activity. | 3 | 3 | yes | 1 |
| 226288 | discovery | 0.2718 | OfficeClickToRun.exe was executed on workstation5.theshire.local without command line arguments, potentially used to query system state or leverage living-off-the-land binaries. | 1 | 3 | yes | 1 |
| 328928 | discovery | 0.9744 | A potential network sniffing tool, dumpcap.exe, was executed on workstation5.theshire.local. This activity may be associated with reconnaissance or discovery behavior. | 2 | 3 | yes | 1 |
| 55244 | lateral-movement | 0.4890 | Suspicious PowerShell execution detected on workstation5.theshire.local, potentially indicating lateral movement activity. | 2 | 3 | yes | 1 |
| 242388 | lateral-movement | 0.4890 | A PowerShell execution event was detected on workstation5.theshire.local, which may indicate potential lateral movement or administrative activity. | 2 | 3 | yes | 1 |
| 236060 | lateral-movement | 0.4890 | A PowerShell execution event was observed on workstation5.theshire.local, which may indicate unauthorized lateral movement activity utilizing built-in scripting tools. | 2 | 3 | yes | 1 |
| 185019 | benign | 0.9723 | A routine process execution event was logged for system process svchost.exe on workstation5.theshire.local. The event exhibits normal characteristics of Windows service hosting activity. | 2 | 2 | yes | 1 |
| 131215 | benign | 0.9723 | A routine execution of the system service host process was observed on workstation5.theshire.local. | 2 | 2 | yes | 1 |
| 165121 | benign | 0.9723 | A routine process execution of svchost.exe was observed on workstation5.theshire.local. The event has been classified as benign with high confidence. | 2 | 2 | yes | 1 |
